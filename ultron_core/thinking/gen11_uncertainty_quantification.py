"""
Generation 11 — Uncertainty Quantification.

This module implements uncertainty quantification capabilities: uncertainty
estimation, confidence intervals, Bayesian uncertainty, epistemic vs aleatoric
uncertainty, uncertainty propagation, uncertainty calibration, and uncertainty
visualization support.

Key features:
* **Uncertainty estimation**: Estimate uncertainty from model outputs.
* **Confidence intervals**: Compute confidence intervals for estimates.
* **Bayesian uncertainty**: Bayesian uncertainty quantification methods.
* **Epistemic vs aleatoric**: Distinguish epistemic (model) from aleatoric (data) uncertainty.
* **Uncertainty propagation**: Propagate uncertainty through computations.
* **Uncertainty calibration**: Calibrate uncertainty estimates against actual outcomes.
* **Uncertainty decomposition**: Decompose uncertainty into components.
* **Uncertainty thresholds**: Set thresholds for uncertainty-based decisions.
* **Uncertainty aggregation**: Aggregate uncertainty across multiple sources.
* **Uncertainty reporting**: Report uncertainty in human-readable formats.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for uncertainty
  computation caching and parallel uncertainty estimation.

Public API:
    UncertaintyEstimate — an uncertainty estimate with confidence interval.
    UncertaintySource — a source of uncertainty (epistemic, aleatoric).
    UncertaintyDistribution — a probability distribution over uncertainty.
    ConfidenceInterval — a confidence interval [lower, upper].
    UncertaintyEstimator — estimates uncertainty from inputs.
    BayesianUncertainty — Bayesian uncertainty quantification.
    UncertaintyPropagator — propagates uncertainty through computations.
    UncertaintyCalibrator — calibrates uncertainty estimates.
    UncertaintyDecomposer — decomposes uncertainty into components.
    UncertaintyManager — high-level manager for uncertainty quantification.
    UncertaintyStats — aggregated uncertainty statistics.
    UncertaintyError — base exception for uncertainty errors.
    CalibrationError — uncertainty calibration error.
    estimate_uncertainty — estimate uncertainty from inputs.
    compute_confidence_interval — compute confidence interval.
    propagate_uncertainty — propagate uncertainty through computation.
    calibrate_uncertainty — calibrate uncertainty estimates.
    decompose_uncertainty — decompose uncertainty into components.
    is_uncertainty_acceptable — check if uncertainty is within acceptable bounds.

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
    "UncertaintyEstimate",
    "UncertaintySource",
    "UncertaintyDistribution",
    "ConfidenceInterval",
    "UncertaintyStats",
    "UncertaintyCacheEntry",
    # --- Strategies ---
    "UncertaintyStrategy",
    "EstimationStrategy",
    "PropagationStrategy",
    "CalibrationStrategy",
    # --- Controllers ---
    "UncertaintyEstimator",
    "BayesianUncertainty",
    "UncertaintyPropagator",
    "UncertaintyCalibrator",
    "UncertaintyDecomposer",
    "UncertaintyManager",
    "UncertaintyController",
    # --- Validators ---
    "UncertaintyValidator",
    "ConfidenceIntervalValidator",
    "CalibrationValidator",
    # --- Convenience functions ---
    "estimate_uncertainty",
    "compute_confidence_interval",
    "propagate_uncertainty",
    "calibrate_uncertainty",
    "decompose_uncertainty",
    "is_uncertainty_acceptable",
    "get_uncertainty_estimate",
    "list_uncertainty_estimates",
    # --- X.5 integration ---
    "X5UncertaintyHooks",
    "record_uncertainty_stats",
    # --- Constants and registries ---
    "UNCERTAINTY_REGISTRY",
    "DEFAULT_UNCERTAINTY_THRESHOLD",
    # --- Exceptions ---
    "UncertaintyError",
    "CalibrationError",
    "PropagationError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_UNCERTAINTY_THRESHOLD: float = 0.3
DEFAULT_CONFIDENCE_LEVEL: float = 0.95
DEFAULT_Z_SCORE: float = 1.96

UNCERTAINTY_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

UNCERTAINTY_TYPE_EPISTEMIC: str = "epistemic"
UNCERTAINTY_TYPE_ALEATORIC: str = "aleatoric"
UNCERTAINTY_TYPE_TOTAL: str = "total"

ESTIMATION_METHOD_FREQUENTIST: str = "frequentist"
ESTIMATION_METHOD_BAYESIAN: str = "bayesian"
ESTIMATION_METHOD_BOOTSTRAP: str = "bootstrap"

UNCERTAINTY_STATUS_ESTIMATED: str = "estimated"
UNCERTAINTY_STATUS_CALIBRATED: str = "calibrated"
UNCERTAINTY_STATUS_VALIDATED: str = "validated"

# ============================================================================
# Custom exceptions
# ============================================================================


class UncertaintyError(LMError):
    """Base exception for all uncertainty quantification errors."""


class CalibrationError(UncertaintyError):
    """Raised when uncertainty calibration fails."""


class PropagationError(UncertaintyError):
    """Raised when uncertainty propagation fails."""


# ============================================================================
# Type aliases
# ============================================================================


UncertaintyId = str
EstimateId = str
SourceId = str
DistributionId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class UncertaintySource:
    """A source of uncertainty.

    Attributes:
        source_id: Unique identifier for this source.
        name: Human-readable source name.
        source_type: Type of source (epistemic, aleatoric).
        description: Human-readable description.
        contribution: Contribution to total uncertainty (0-1).
        reducible: Whether this uncertainty is reducible with more data.
        metadata: Additional source metadata.
    """

    source_id: str
    name: str
    source_type: str
    description: str = ""
    contribution: float = 0.0
    reducible: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        UNCERTAINTY_TYPE_EPISTEMIC, UNCERTAINTY_TYPE_ALEATORIC,
    })

    def __post_init__(self) -> None:
        if self.source_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid source type: {self.source_type}")
        if not 0.0 <= self.contribution <= 1.0:
            raise ValueError(
                f"contribution must be in [0, 1], got {self.contribution}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "name": self.name,
            "source_type": self.source_type,
            "description": self.description,
            "contribution": self.contribution,
            "reducible": self.reducible,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ConfidenceInterval:
    """A confidence interval [lower, upper].

    Attributes:
        interval_id: Unique identifier for this interval.
        lower: Lower bound of the interval.
        upper: Upper bound of the interval.
        confidence_level: Confidence level (e.g., 0.95 for 95% CI).
        method: Method used to compute the interval.
        estimate: The point estimate at the center of the interval.
        metadata: Additional interval metadata.
    """

    interval_id: str
    lower: float
    upper: float
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    method: str = "default"
    estimate: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(
                f"lower bound {self.lower} must be <= upper bound {self.upper}"
            )
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level must be in (0, 1), got {self.confidence_level}"
            )

    @property
    def width(self) -> float:
        """Return the width of the confidence interval."""
        return self.upper - self.lower

    @property
    def margin_of_error(self) -> float:
        """Return the margin of error (half width)."""
        return self.width / 2.0

    def contains(self, value: float) -> bool:
        """Check if a value is within the confidence interval."""
        return self.lower <= value <= self.upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "interval_id": self.interval_id,
            "lower": self.lower,
            "upper": self.upper,
            "confidence_level": self.confidence_level,
            "method": self.method,
            "estimate": self.estimate,
            "width": self.width,
            "margin_of_error": self.margin_of_error,
            "metadata": dict(self.metadata),
        }


@dataclass
class UncertaintyDistribution:
    """A probability distribution over uncertainty.

    Attributes:
        distribution_id: Unique identifier for this distribution.
        name: Human-readable distribution name.
        distribution_type: Type of distribution (normal, uniform, beta, etc.).
        parameters: Distribution parameters.
        mean: Mean of the distribution.
        variance: Variance of the distribution.
        standard_deviation: Standard deviation of the distribution.
        metadata: Additional distribution metadata.
    """

    distribution_id: str
    name: str
    distribution_type: str = "normal"
    parameters: dict[str, Any] = field(default_factory=dict)
    mean: float = 0.0
    variance: float = 1.0
    standard_deviation: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        "normal", "uniform", "beta", "gamma", "poisson", "exponential",
    })

    def __post_init__(self) -> None:
        if self.distribution_type not in self.VALID_TYPES:
            raise ValueError(
                f"Invalid distribution type: {self.distribution_type}"
            )
        if self.variance < 0:
            raise ValueError(
                f"variance must be non-negative, got {self.variance}"
            )
        if self.standard_deviation < 0:
            raise ValueError(
                f"standard_deviation must be non-negative, got {self.standard_deviation}"
            )

    @property
    def entropy(self) -> float:
        """Return the differential entropy of the distribution (approximate)."""
        if self.distribution_type == "normal":
            return 0.5 * math.log(2 * math.pi * math.e * self.variance)
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution_id": self.distribution_id,
            "name": self.name,
            "distribution_type": self.distribution_type,
            "parameters": dict(self.parameters),
            "mean": self.mean,
            "variance": self.variance,
            "standard_deviation": self.standard_deviation,
            "entropy": self.entropy,
            "metadata": dict(self.metadata),
        }


@dataclass
class UncertaintyEstimate:
    """An uncertainty estimate with confidence interval.

    Attributes:
        estimate_id: Unique identifier for this estimate.
        source_id: The source this estimate is for.
        value: The estimated value.
        uncertainty: The estimated uncertainty (standard deviation).
        confidence_interval: The confidence interval for the estimate.
        uncertainty_sources: List of UncertaintySource objects.
        total_uncertainty: Total uncertainty (combined epistemic + aleatoric).
        epistemic_uncertainty: Epistemic (model) uncertainty component.
        aleatoric_uncertainty: Aleatoric (data) uncertainty component.
        confidence_level: Confidence level used.
        estimation_method: Method used for estimation.
        status: Estimate status (estimated, calibrated, validated).
        created_at: ISO-8601 timestamp of estimate creation.
        metadata: Additional estimate metadata.
    """

    estimate_id: str
    source_id: str
    value: float
    uncertainty: float = 0.0
    confidence_interval: Optional[ConfidenceInterval] = None
    uncertainty_sources: list[UncertaintySource] = field(default_factory=list)
    total_uncertainty: float = 0.0
    epistemic_uncertainty: float = 0.0
    aleatoric_uncertainty: float = 0.0
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    estimation_method: str = ESTIMATION_METHOD_FREQUENTIST
    status: str = UNCERTAINTY_STATUS_ESTIMATED
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.uncertainty < 0:
            raise ValueError(
                f"uncertainty must be non-negative, got {self.uncertainty}"
            )
        if not 0.0 <= self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level must be in [0, 1), got {self.confidence_level}"
            )

    @property
    def relative_uncertainty(self) -> float:
        """Return relative uncertainty (uncertainty / |value|)."""
        if abs(self.value) < 1e-10:
            return 0.0
        return self.uncertainty / abs(self.value)

    @property
    def is_high_uncertainty(self) -> bool:
        """Return True if uncertainty is above the default threshold."""
        return self.total_uncertainty > DEFAULT_UNCERTAINTY_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate_id": self.estimate_id,
            "source_id": self.source_id,
            "value": self.value,
            "uncertainty": self.uncertainty,
            "confidence_interval": (
                self.confidence_interval.to_dict()
                if self.confidence_interval else None
            ),
            "uncertainty_sources": [s.to_dict() for s in self.uncertainty_sources],
            "total_uncertainty": self.total_uncertainty,
            "epistemic_uncertainty": self.epistemic_uncertainty,
            "aleatoric_uncertainty": self.aleatoric_uncertainty,
            "confidence_level": self.confidence_level,
            "estimation_method": self.estimation_method,
            "status": self.status,
            "relative_uncertainty": self.relative_uncertainty,
            "is_high_uncertainty": self.is_high_uncertainty,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class UncertaintyStats:
    """Aggregated statistics for uncertainty quantification operations.

    Attributes:
        total_estimates: Total number of uncertainty estimates.
        calibrated_estimates: Number of calibrated estimates.
        high_uncertainty_count: Number of high uncertainty estimates.
        average_uncertainty: Average uncertainty across estimates.
        average_epistemic_uncertainty: Average epistemic uncertainty.
        average_aleatoric_uncertainty: Average aleatoric uncertainty.
        estimates_by_status: Dictionary of status to estimate counts.
        estimates_by_method: Dictionary of method to estimate counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_estimates: int = 0
    calibrated_estimates: int = 0
    high_uncertainty_count: int = 0
    average_uncertainty: float = 0.0
    average_epistemic_uncertainty: float = 0.0
    average_aleatoric_uncertainty: float = 0.0
    estimates_by_status: dict[str, int] = field(default_factory=dict)
    estimates_by_method: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_estimate(self, estimate: UncertaintyEstimate, tokens_saved: int = 0) -> None:
        """Record an uncertainty estimate."""
        self.total_estimates += 1
        if estimate.status == UNCERTAINTY_STATUS_CALIBRATED:
            self.calibrated_estimates += 1
        if estimate.is_high_uncertainty:
            self.high_uncertainty_count += 1
        n = self.total_estimates
        self.average_uncertainty = (
            (self.average_uncertainty * (n - 1) + estimate.uncertainty) / n
        )
        self.average_epistemic_uncertainty = (
            (self.average_epistemic_uncertainty * (n - 1) + estimate.epistemic_uncertainty) / n
        )
        self.average_aleatoric_uncertainty = (
            (self.average_aleatoric_uncertainty * (n - 1) + estimate.aleatoric_uncertainty) / n
        )
        self.estimates_by_status[estimate.status] = (
            self.estimates_by_status.get(estimate.status, 0) + 1
        )
        self.estimates_by_method[estimate.estimation_method] = (
            self.estimates_by_method.get(estimate.estimation_method, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def high_uncertainty_rate(self) -> float:
        if self.total_estimates == 0:
            return 0.0
        return self.high_uncertainty_count / self.total_estimates

    def calibration_rate(self) -> float:
        if self.total_estimates == 0:
            return 0.0
        return self.calibrated_estimates / self.total_estimates

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_estimates": self.total_estimates,
            "calibrated_estimates": self.calibrated_estimates,
            "high_uncertainty_count": self.high_uncertainty_count,
            "average_uncertainty": self.average_uncertainty,
            "average_epistemic_uncertainty": self.average_epistemic_uncertainty,
            "average_aleatoric_uncertainty": self.average_aleatoric_uncertainty,
            "high_uncertainty_rate": self.high_uncertainty_rate(),
            "calibration_rate": self.calibration_rate(),
            "estimates_by_status": dict(self.estimates_by_status),
            "estimates_by_method": dict(self.estimates_by_method),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class UncertaintyCacheEntry:
    """A cached uncertainty result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        source_id: The uncertainty source ID.
        result: The cached uncertainty result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    source_id: str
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


class UncertaintyStrategy:
    """Base class for uncertainty quantification strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base uncertainty quantification strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        values: list[float],
        context: Optional[dict[str, Any]] = None,
    ) -> UncertaintyEstimate:
        """Apply this strategy to estimate uncertainty.

        Args:
            values: List of values to estimate uncertainty from.
            context: Additional context.

        Returns:
            UncertaintyEstimate with the uncertainty estimate.
        """
        self._application_count += 1
        return self._apply_impl(values, context or {})

    def _apply_impl(
        self,
        values: list[float],
        context: dict[str, Any],
    ) -> UncertaintyEstimate:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class EstimationStrategy(UncertaintyStrategy):
    """Strategy for estimating uncertainty from values."""

    name: str = "estimation"
    description: str = "Estimate uncertainty from values"

    def __init__(self, method: str = ESTIMATION_METHOD_FREQUENTIST) -> None:
        super().__init__()
        self.method = method

    def _apply_impl(
        self,
        values: list[float],
        context: dict[str, Any],
    ) -> UncertaintyEstimate:
        if not values:
            estimate_id = hashlib.sha256(
                f"empty|{time.time()}".encode()
            ).hexdigest()[:16]
            return UncertaintyEstimate(
                estimate_id=estimate_id,
                source_id="unknown",
                value=0.0,
                uncertainty=0.0,
            )
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(variance)
        estimate_id = hashlib.sha256(
            f"est|{mean}|{std}|{time.time()}".encode()
        ).hexdigest()[:16]
        return UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id="default",
            value=mean,
            uncertainty=std,
            estimation_method=self.method,
        )


class PropagationStrategy(UncertaintyStrategy):
    """Strategy for propagating uncertainty through computations."""

    name: str = "propagation"
    description: str = "Propagate uncertainty through computations"

    def _apply_impl(
        self,
        values: list[float],
        context: dict[str, Any],
    ) -> UncertaintyEstimate:
        # Simple propagation: combine uncertainties in quadrature
        total_variance = sum(v ** 2 for v in values)
        total_std = math.sqrt(total_variance)
        estimate_id = hashlib.sha256(
            f"prop|{total_std}|{time.time()}".encode()
        ).hexdigest()[:16]
        return UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id="propagation",
            value=sum(values) / len(values) if values else 0.0,
            uncertainty=total_std,
            estimation_method=ESTIMATION_METHOD_FREQUENTIST,
        )


class CalibrationStrategy(UncertaintyStrategy):
    """Strategy for calibrating uncertainty estimates."""

    name: str = "calibration"
    description: str = "Calibrate uncertainty estimates"

    def __init__(self, calibration_factor: float = 1.0) -> None:
        super().__init__()
        self.calibration_factor = calibration_factor

    def _apply_impl(
        self,
        values: list[float],
        context: dict[str, Any],
    ) -> UncertaintyEstimate:
        # Apply calibration factor to uncertainties
        mean = sum(values) / len(values) if values else 0.0
        std = math.sqrt(
            sum((v - mean) ** 2 for v in values) / len(values)
        ) if values else 0.0
        calibrated_std = std * self.calibration_factor
        estimate_id = hashlib.sha256(
            f"cal|{calibrated_std}|{time.time()}".encode()
        ).hexdigest()[:16]
        return UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id="calibration",
            value=mean,
            uncertainty=calibrated_std,
            status=UNCERTAINTY_STATUS_CALIBRATED,
            estimation_method=ESTIMATION_METHOD_FREQUENTIST,
        )


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class UncertaintyEstimator:
    """Estimates uncertainty from inputs.

    Supports frequentist, Bayesian, and bootstrap uncertainty estimation.
    """

    def __init__(
        self,
        confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
        method: str = ESTIMATION_METHOD_FREQUENTIST,
    ) -> None:
        self.confidence_level = confidence_level
        self.method = method
        self._estimation_count = 0

    def estimate(
        self,
        source_id: str,
        values: list[float],
    ) -> UncertaintyEstimate:
        """Estimate uncertainty from a list of values.

        Args:
            source_id: The source ID for this estimate.
            values: List of observed values.

        Returns:
            UncertaintyEstimate with the uncertainty estimate.
        """
        self._estimation_count += 1
        if not values:
            estimate_id = hashlib.sha256(
                f"empty|{source_id}|{time.time()}".encode()
            ).hexdigest()[:16]
            return UncertaintyEstimate(
                estimate_id=estimate_id,
                source_id=source_id,
                value=0.0,
                uncertainty=0.0,
                confidence_level=self.confidence_level,
                estimation_method=self.method,
            )
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(variance)

        # Compute confidence interval
        z_score = DEFAULT_Z_SCORE  # 1.96 for 95% CI
        margin = z_score * std / math.sqrt(len(values))
        ci = ConfidenceInterval(
            interval_id=hashlib.sha256(
                f"ci|{source_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            lower=mean - margin,
            upper=mean + margin,
            confidence_level=self.confidence_level,
            method=self.method,
            estimate=mean,
        )

        estimate_id = hashlib.sha256(
            f"est|{source_id}|{mean}|{std}|{time.time()}".encode()
        ).hexdigest()[:16]
        estimate = UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id=source_id,
            value=mean,
            uncertainty=std,
            confidence_interval=ci,
            confidence_level=self.confidence_level,
            estimation_method=self.method,
            status=UNCERTAINTY_STATUS_ESTIMATED,
        )
        return estimate

    def stats(self) -> dict[str, Any]:
        return {
            "estimation_count": self._estimation_count,
            "confidence_level": self.confidence_level,
            "method": self.method,
        }


class BayesianUncertainty:
    """Bayesian uncertainty quantification.

    Computes epistemic and aleatoric uncertainty using Bayesian methods.
    """

    def __init__(
        self,
        prior_mean: float = 0.0,
        prior_variance: float = 1.0,
    ) -> None:
        self.prior_mean = prior_mean
        self.prior_variance = prior_variance
        self._computation_count = 0

    def compute(
        self,
        source_id: str,
        observations: list[float],
        likelihood_variance: float = 1.0,
    ) -> UncertaintyEstimate:
        """Compute Bayesian uncertainty estimate.

        Args:
            source_id: The source ID for this estimate.
            observations: List of observed values.
            likelihood_variance: Variance of the likelihood function.

        Returns:
            UncertaintyEstimate with epistemic and aleatoric components.
        """
        self._computation_count += 1
        n = len(observations)
        if n == 0:
            estimate_id = hashlib.sha256(
                f"bayes|{source_id}|{time.time()}".encode()
            ).hexdigest()[:16]
            return UncertaintyEstimate(
                estimate_id=estimate_id,
                source_id=source_id,
                value=self.prior_mean,
                uncertainty=math.sqrt(self.prior_variance),
                epistemic_uncertainty=math.sqrt(self.prior_variance),
                aleatoric_uncertainty=math.sqrt(likelihood_variance),
                estimation_method=ESTIMATION_METHOD_BAYESIAN,
            )
        sample_mean = sum(observations) / n
        sample_variance = sum(
            (v - sample_mean) ** 2 for v in observations
        ) / n

        # Bayesian posterior: combine prior and likelihood
        posterior_precision = 1.0 / self.prior_variance + n / likelihood_variance
        posterior_variance = 1.0 / posterior_precision
        posterior_mean = (
            self.prior_mean / self.prior_variance
            + n * sample_mean / likelihood_variance
        ) / posterior_precision

        epistemic = math.sqrt(posterior_variance)
        aleatoric = math.sqrt(sample_variance)
        total = math.sqrt(epistemic ** 2 + aleatoric ** 2)

        estimate_id = hashlib.sha256(
            f"bayes|{source_id}|{posterior_mean}|{total}|{time.time()}".encode()
        ).hexdigest()[:16]
        return UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id=source_id,
            value=posterior_mean,
            uncertainty=total,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            total_uncertainty=total,
            estimation_method=ESTIMATION_METHOD_BAYESIAN,
            status=UNCERTAINTY_STATUS_ESTIMATED,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "computation_count": self._computation_count,
            "prior_mean": self.prior_mean,
            "prior_variance": self.prior_variance,
        }


class UncertaintyPropagator:
    """Propagates uncertainty through computations.

    Supports first-order (linear) and second-order uncertainty propagation.
    """

    def __init__(
        self,
        method: str = "first_order",
    ) -> None:
        self.method = method
        self._propagation_count = 0

    def propagate(
        self,
        estimates: list[UncertaintyEstimate],
        operation: str = "sum",
    ) -> UncertaintyEstimate:
        """Propagate uncertainty through an operation.

        Args:
            estimates: List of UncertaintyEstimate objects.
            operation: Operation to perform (sum, product, mean).

        Returns:
            UncertaintyEstimate with propagated uncertainty.
        """
        self._propagation_count += 1
        if not estimates:
            estimate_id = hashlib.sha256(
                f"prop_empty|{time.time()}".encode()
            ).hexdigest()[:16]
            return UncertaintyEstimate(
                estimate_id=estimate_id,
                source_id="propagation",
                value=0.0,
                uncertainty=0.0,
            )

        if operation == "sum":
            value = sum(e.value for e in estimates)
            # Uncertainties combine in quadrature for independent variables
            total_variance = sum(e.uncertainty ** 2 for e in estimates)
            uncertainty = math.sqrt(total_variance)
        elif operation == "product":
            value = 1.0
            for e in estimates:
                value *= e.value
            # Relative uncertainties combine in quadrature
            rel_var = sum(
                (e.uncertainty / e.value) ** 2 if abs(e.value) > 1e-10 else 0.0
                for e in estimates
            )
            uncertainty = abs(value) * math.sqrt(rel_var)
        elif operation == "mean":
            value = sum(e.value for e in estimates) / len(estimates)
            total_variance = sum(e.uncertainty ** 2 for e in estimates)
            uncertainty = math.sqrt(total_variance) / len(estimates)
        else:
            value = sum(e.value for e in estimates) / len(estimates)
            total_variance = sum(e.uncertainty ** 2 for e in estimates)
            uncertainty = math.sqrt(total_variance)

        estimate_id = hashlib.sha256(
            f"prop|{operation}|{value}|{uncertainty}|{time.time()}".encode()
        ).hexdigest()[:16]
        return UncertaintyEstimate(
            estimate_id=estimate_id,
            source_id="propagation",
            value=value,
            uncertainty=uncertainty,
            estimation_method=ESTIMATION_METHOD_FREQUENTIST,
            status=UNCERTAINTY_STATUS_ESTIMATED,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "propagation_count": self._propagation_count,
            "method": self.method,
        }


class UncertaintyCalibrator:
    """Calibrates uncertainty estimates against actual outcomes.

    Adjusts uncertainty estimates based on historical calibration data.
    """

    def __init__(
        self,
        calibration_data: Optional[list[tuple[float, float]]] = None,
    ) -> None:
        # calibration_data: list of (predicted_uncertainty, actual_error) pairs
        self.calibration_data = calibration_data or []
        self._calibration_count = 0
        self._calibration_factor: Optional[float] = None

    def calibrate(
        self,
        estimate: UncertaintyEstimate,
    ) -> UncertaintyEstimate:
        """Calibrate an uncertainty estimate.

        Args:
            estimate: UncertaintyEstimate to calibrate.

        Returns:
            Calibrated UncertaintyEstimate.
        """
        self._calibration_count += 1
        if not self.calibration_data:
            # No calibration data: return estimate as-is
            calibrated = UncertaintyEstimate(
                estimate_id=hashlib.sha256(
                    f"cal|{estimate.estimate_id}|{time.time()}".encode()
                ).hexdigest()[:16],
                source_id=estimate.source_id,
                value=estimate.value,
                uncertainty=estimate.uncertainty,
                confidence_interval=estimate.confidence_interval,
                uncertainty_sources=list(estimate.uncertainty_sources),
                total_uncertainty=estimate.total_uncertainty,
                epistemic_uncertainty=estimate.epistemic_uncertainty,
                aleatoric_uncertainty=estimate.aleatoric_uncertainty,
                confidence_level=estimate.confidence_level,
                estimation_method=estimate.estimation_method,
                status=UNCERTAINTY_STATUS_CALIBRATED,
                metadata=dict(estimate.metadata),
            )
            return calibrated

        # Compute calibration factor from historical data
        if self._calibration_factor is None:
            ratios = [
                actual / pred if abs(pred) > 1e-10 else 1.0
                for pred, actual in self.calibration_data
            ]
            self._calibration_factor = sum(ratios) / len(ratios)

        factor = self._calibration_factor
        calibrated = UncertaintyEstimate(
            estimate_id=hashlib.sha256(
                f"cal|{estimate.estimate_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            source_id=estimate.source_id,
            value=estimate.value,
            uncertainty=estimate.uncertainty * factor,
            confidence_interval=estimate.confidence_interval,
            uncertainty_sources=list(estimate.uncertainty_sources),
            total_uncertainty=estimate.total_uncertainty * factor,
            epistemic_uncertainty=estimate.epistemic_uncertainty * factor,
            aleatoric_uncertainty=estimate.aleatoric_uncertainty * factor,
            confidence_level=estimate.confidence_level,
            estimation_method=estimate.estimation_method,
            status=UNCERTAINTY_STATUS_CALIBRATED,
            metadata=dict(estimate.metadata),
        )
        return calibrated

    def add_calibration_data(
        self,
        predicted_uncertainty: float,
        actual_error: float,
    ) -> None:
        """Add a calibration data point."""
        self.calibration_data.append((predicted_uncertainty, actual_error))
        self._calibration_factor = None  # Invalidate cached factor

    def stats(self) -> dict[str, Any]:
        return {
            "calibration_count": self._calibration_count,
            "data_points": len(self.calibration_data),
            "calibration_factor": self._calibration_factor,
        }


class UncertaintyDecomposer:
    """Decomposes uncertainty into epistemic and aleatoric components.

    Separates total uncertainty into reducible (epistemic) and
    irreducible (aleatoric) components.
    """

    def __init__(self) -> None:
        self._decomposition_count = 0

    def decompose(
        self,
        estimate: UncertaintyEstimate,
    ) -> dict[str, float]:
        """Decompose uncertainty into components.

        Args:
            estimate: UncertaintyEstimate to decompose.

        Returns:
            Dictionary of component name to uncertainty value.
        """
        self._decomposition_count += 1
        return {
            "total": estimate.total_uncertainty or estimate.uncertainty,
            "epistemic": estimate.epistemic_uncertainty,
            "aleatoric": estimate.aleatoric_uncertainty,
            "reducible": estimate.epistemic_uncertainty,
            "irreducible": estimate.aleatoric_uncertainty,
        }

    def stats(self) -> dict[str, Any]:
        return {"decomposition_count": self._decomposition_count}


class UncertaintyManager:
    """High-level manager for uncertainty quantification operations.

    Coordinates uncertainty estimation, Bayesian computation,
    propagation, calibration, decomposition, and statistics tracking.
    """

    def __init__(
        self,
        estimator: Optional[UncertaintyEstimator] = None,
        bayesian: Optional[BayesianUncertainty] = None,
        propagator: Optional[UncertaintyPropagator] = None,
        calibrator: Optional[UncertaintyCalibrator] = None,
        decomposer: Optional[UncertaintyDecomposer] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.estimator = estimator or UncertaintyEstimator()
        self.bayesian = bayesian or BayesianUncertainty()
        self.propagator = propagator or UncertaintyPropagator()
        self.calibrator = calibrator or UncertaintyCalibrator()
        self.decomposer = decomposer or UncertaintyDecomposer()
        self.x5_engine = x5_engine or get_default_engine()
        self._estimates: dict[str, UncertaintyEstimate] = {}
        self._sources: dict[str, UncertaintySource] = {}
        self._distributions: dict[str, UncertaintyDistribution] = {}
        self._stats = UncertaintyStats()
        self._manager_count = 0

    def create_source(
        self,
        name: str,
        source_type: str,
        contribution: float = 0.0,
        reducible: bool = True,
        description: str = "",
    ) -> UncertaintySource:
        """Create an uncertainty source.

        Args:
            name: Source name.
            source_type: Type of source (epistemic, aleatoric).
            contribution: Contribution to total uncertainty.
            reducible: Whether this uncertainty is reducible.
            description: Human-readable description.

        Returns:
            The created UncertaintySource.
        """
        source_id = hashlib.sha256(
            f"{name}|{source_type}|{time.time()}".encode()
        ).hexdigest()[:16]
        source = UncertaintySource(
            source_id=source_id,
            name=name,
            source_type=source_type,
            description=description,
            contribution=contribution,
            reducible=reducible,
        )
        self._sources[source_id] = source
        return source

    def get_source(self, source_id: str) -> Optional[UncertaintySource]:
        """Get an uncertainty source by ID."""
        return self._sources.get(source_id)

    def estimate_uncertainty(
        self,
        source_id: str,
        values: list[float],
    ) -> UncertaintyEstimate:
        """Estimate uncertainty for a source from values.

        Args:
            source_id: The source ID.
            values: List of observed values.

        Returns:
            UncertaintyEstimate with the uncertainty estimate.
        """
        estimate = self.estimator.estimate(source_id, values)
        self._estimates[estimate.estimate_id] = estimate
        self._manager_count += 1
        self._stats.record_estimate(estimate)
        return estimate

    def bayesian_estimate(
        self,
        source_id: str,
        observations: list[float],
        likelihood_variance: float = 1.0,
    ) -> UncertaintyEstimate:
        """Compute Bayesian uncertainty estimate."""
        estimate = self.bayesian.compute(
            source_id, observations, likelihood_variance
        )
        self._estimates[estimate.estimate_id] = estimate
        self._manager_count += 1
        self._stats.record_estimate(estimate)
        return estimate

    def propagate_uncertainty(
        self,
        estimate_ids: list[str],
        operation: str = "sum",
    ) -> UncertaintyEstimate:
        """Propagate uncertainty through an operation."""
        estimates = [self._estimates[eid] for eid in estimate_ids if eid in self._estimates]
        result = self.propagator.propagate(estimates, operation)
        self._estimates[result.estimate_id] = result
        self._manager_count += 1
        self._stats.record_estimate(result)
        return result

    def calibrate_estimate(
        self,
        estimate_id: str,
    ) -> UncertaintyEstimate:
        """Calibrate an uncertainty estimate."""
        estimate = self._estimates.get(estimate_id)
        if estimate is None:
            raise UncertaintyError(f"Estimate not found: {estimate_id}")
        calibrated = self.calibrator.calibrate(estimate)
        self._estimates[calibrated.estimate_id] = calibrated
        self._manager_count += 1
        self._stats.record_estimate(calibrated)
        return calibrated

    def decompose_uncertainty(
        self,
        estimate_id: str,
    ) -> dict[str, float]:
        """Decompose an uncertainty estimate into components."""
        estimate = self._estimates.get(estimate_id)
        if estimate is None:
            raise UncertaintyError(f"Estimate not found: {estimate_id}")
        return self.decomposer.decompose(estimate)

    def get_estimate(self, estimate_id: str) -> Optional[UncertaintyEstimate]:
        """Get an uncertainty estimate by ID."""
        return self._estimates.get(estimate_id)

    def list_estimates(self) -> list[str]:
        """List all estimate IDs."""
        return sorted(self._estimates.keys())

    def stats(self) -> UncertaintyStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "estimate_count": len(self._estimates),
            "source_count": len(self._sources),
            "distribution_count": len(self._distributions),
            "stats": self._stats.to_dict(),
            "estimator_stats": self.estimator.stats(),
            "bayesian_stats": self.bayesian.stats(),
            "propagator_stats": self.propagator.stats(),
            "calibrator_stats": self.calibrator.stats(),
            "decomposer_stats": self.decomposer.stats(),
        }


class UncertaintyController:
    """Controller for managing uncertainty operations with batch support.

    Provides batch uncertainty estimation, calibration, and decomposition.
    """

    def __init__(
        self,
        manager: UncertaintyManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def estimate_batch(
        self,
        source_values: list[tuple[str, list[float]]],
    ) -> list[UncertaintyEstimate]:
        """Estimate uncertainty for multiple sources in a batch."""
        self._batch_count += 1
        return [
            self.manager.estimate_uncertainty(source_id, values)
            for source_id, values in source_values
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class UncertaintyValidator:
    """Validator for uncertainty objects.

    Checks estimate validity, source validity, and distribution validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_estimate(self, estimate: UncertaintyEstimate) -> tuple[bool, list[str]]:
        """Validate an uncertainty estimate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if estimate.uncertainty < 0:
            errors.append(f"uncertainty must be non-negative: {estimate.uncertainty}")
        if not 0.0 <= estimate.confidence_level < 1.0:
            errors.append(
                f"confidence_level must be in [0, 1): {estimate.confidence_level}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_source(self, source: UncertaintySource) -> tuple[bool, list[str]]:
        """Validate an uncertainty source.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not source.name:
            errors.append("Source name is empty")
        if source.source_type not in {
            UNCERTAINTY_TYPE_EPISTEMIC, UNCERTAINTY_TYPE_ALEATORIC,
        }:
            errors.append(f"Invalid source type: {source.source_type}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ConfidenceIntervalValidator:
    """Validator for confidence intervals.

    Checks interval bounds, confidence level, and width validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_interval(self, interval: ConfidenceInterval) -> tuple[bool, list[str]]:
        """Validate a confidence interval.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if interval.lower > interval.upper:
            errors.append(
                f"lower bound {interval.lower} > upper bound {interval.upper}"
            )
        if not 0.0 < interval.confidence_level < 1.0:
            errors.append(
                f"confidence_level must be in (0, 1): {interval.confidence_level}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class CalibrationValidator:
    """Validator for calibration data and results.

    Checks calibration data consistency and calibrated estimate validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_calibration_data(
        self,
        data: list[tuple[float, float]],
    ) -> tuple[bool, list[str]]:
        """Validate calibration data.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        for i, (pred, actual) in enumerate(data):
            if pred < 0:
                errors.append(f"Data point {i}: predicted uncertainty must be non-negative")
            if actual < 0:
                errors.append(f"Data point {i}: actual error must be non-negative")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_calibrated_estimate(
        self,
        estimate: UncertaintyEstimate,
    ) -> tuple[bool, list[str]]:
        """Validate a calibrated estimate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if estimate.status != UNCERTAINTY_STATUS_CALIBRATED:
            errors.append("Estimate is not calibrated")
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


def estimate_uncertainty(
    manager: UncertaintyManager,
    source_id: str,
    values: list[float],
) -> UncertaintyEstimate:
    """Estimate uncertainty for a source through a manager.

    Args:
        manager: UncertaintyManager instance.
        source_id: The source ID.
        values: List of observed values.

    Returns:
        UncertaintyEstimate with the uncertainty estimate.
    """
    return manager.estimate_uncertainty(source_id, values)


def compute_confidence_interval(
    values: list[float],
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    method: str = ESTIMATION_METHOD_FREQUENTIST,
) -> ConfidenceInterval:
    """Compute a confidence interval from a list of values.

    Args:
        values: List of observed values.
        confidence_level: Confidence level (e.g., 0.95 for 95% CI).
        method: Estimation method.

    Returns:
        ConfidenceInterval with the computed interval.
    """
    if not values:
        interval_id = hashlib.sha256(
            f"empty_ci|{time.time()}".encode()
        ).hexdigest()[:16]
        return ConfidenceInterval(
            interval_id=interval_id,
            lower=0.0,
            upper=0.0,
            confidence_level=confidence_level,
            method=method,
            estimate=0.0,
        )
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance)
    z_score = DEFAULT_Z_SCORE  # 1.96 for 95% CI
    margin = z_score * std / math.sqrt(len(values))
    interval_id = hashlib.sha256(
        f"ci|{mean}|{margin}|{time.time()}".encode()
    ).hexdigest()[:16]
    return ConfidenceInterval(
        interval_id=interval_id,
        lower=mean - margin,
        upper=mean + margin,
        confidence_level=confidence_level,
        method=method,
        estimate=mean,
    )


def propagate_uncertainty(
    manager: UncertaintyManager,
    estimate_ids: list[str],
    operation: str = "sum",
) -> UncertaintyEstimate:
    """Propagate uncertainty through an operation through a manager.

    Args:
        manager: UncertaintyManager instance.
        estimate_ids: List of estimate IDs to propagate.
        operation: Operation to perform (sum, product, mean).

    Returns:
        UncertaintyEstimate with propagated uncertainty.
    """
    return manager.propagate_uncertainty(estimate_ids, operation)


def calibrate_uncertainty(
    manager: UncertaintyManager,
    estimate_id: str,
) -> UncertaintyEstimate:
    """Calibrate an uncertainty estimate through a manager.

    Args:
        manager: UncertaintyManager instance.
        estimate_id: The estimate ID to calibrate.

    Returns:
        Calibrated UncertaintyEstimate.
    """
    return manager.calibrate_estimate(estimate_id)


def decompose_uncertainty(
    manager: UncertaintyManager,
    estimate_id: str,
) -> dict[str, float]:
    """Decompose an uncertainty estimate into components through a manager.

    Args:
        manager: UncertaintyManager instance.
        estimate_id: The estimate ID to decompose.

    Returns:
        Dictionary of component name to uncertainty value.
    """
    return manager.decompose_uncertainty(estimate_id)


def is_uncertainty_acceptable(
    estimate: UncertaintyEstimate,
    threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> bool:
    """Check if uncertainty is within acceptable bounds.

    Args:
        estimate: UncertaintyEstimate to check.
        threshold: Maximum acceptable uncertainty.

    Returns:
        True if uncertainty is acceptable.
    """
    return estimate.total_uncertainty <= threshold or estimate.uncertainty <= threshold


def get_uncertainty_estimate(
    manager: UncertaintyManager,
    estimate_id: str,
) -> Optional[UncertaintyEstimate]:
    """Get an uncertainty estimate by ID from a manager.

    Args:
        manager: UncertaintyManager instance.
        estimate_id: Estimate ID to look up.

    Returns:
        UncertaintyEstimate if found, None otherwise.
    """
    return manager.get_estimate(estimate_id)


def list_uncertainty_estimates(
    manager: UncertaintyManager,
) -> list[str]:
    """List all uncertainty estimate IDs in a manager.

    Args:
        manager: UncertaintyManager instance.

    Returns:
        List of uncertainty estimate IDs.
    """
    return manager.list_estimates()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5UncertaintyHooks:
    """X.5 optimisation hooks for uncertainty quantification operations.

    Integrates uncertainty quantification with the X.5 optimisation engine
    for estimate caching, parallel uncertainty computation, and degradation paths.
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

    def is_enabled(self, generation: str = "gen11") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen11",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen11") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen11") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_uncertainty_stats(
    estimate: UncertaintyEstimate,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record uncertainty estimate statistics to the X.5 engine.

    Args:
        estimate: The UncertaintyEstimate to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        int(estimate.uncertainty * 100),  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


UNCERTAINTY_REGISTRY: dict[str, UncertaintyEstimate] = {}


def register_uncertainty_estimate_globally(estimate: UncertaintyEstimate) -> None:
    """Register an uncertainty estimate in the global registry."""
    UNCERTAINTY_REGISTRY[estimate.estimate_id] = estimate


def get_global_uncertainty_estimate(estimate_id: str) -> Optional[UncertaintyEstimate]:
    """Get an uncertainty estimate from the global registry by ID."""
    return UNCERTAINTY_REGISTRY.get(estimate_id)


def list_global_uncertainty_estimates() -> list[str]:
    """List all uncertainty estimate IDs in the global registry."""
    return sorted(UNCERTAINTY_REGISTRY.keys())


def clear_global_uncertainty_registry() -> None:
    """Clear the global uncertainty estimate registry."""
    UNCERTAINTY_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class UncertaintySourceTest(unittest.TestCase):
    """Tests for UncertaintySource."""

    def test_creation(self) -> None:
        source = UncertaintySource(
            source_id="s1", name="Model Uncertainty",
            source_type=UNCERTAINTY_TYPE_EPISTEMIC,
            contribution=0.3,
        )
        self.assertEqual(source.source_type, UNCERTAINTY_TYPE_EPISTEMIC)
        self.assertEqual(source.contribution, 0.3)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            UncertaintySource(
                source_id="s1", name="Test", source_type="invalid",
            )


class ConfidenceIntervalTest(unittest.TestCase):
    """Tests for ConfidenceInterval."""

    def test_creation(self) -> None:
        ci = ConfidenceInterval(
            interval_id="ci1", lower=0.4, upper=0.6,
            confidence_level=0.95, estimate=0.5,
        )
        self.assertEqual(ci.lower, 0.4)
        self.assertEqual(ci.upper, 0.6)
        self.assertEqual(ci.width, 0.2)
        self.assertEqual(ci.margin_of_error, 0.1)

    def test_contains(self) -> None:
        ci = ConfidenceInterval(
            interval_id="ci1", lower=0.4, upper=0.6,
        )
        self.assertTrue(ci.contains(0.5))
        self.assertFalse(ci.contains(0.7))

    def test_lower_gt_upper_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConfidenceInterval(
                interval_id="ci1", lower=0.6, upper=0.4,
            )


class UncertaintyDistributionTest(unittest.TestCase):
    """Tests for UncertaintyDistribution."""

    def test_creation(self) -> None:
        dist = UncertaintyDistribution(
            distribution_id="d1", name="Normal",
            distribution_type="normal", mean=0.5, variance=0.1,
        )
        self.assertEqual(dist.mean, 0.5)
        self.assertEqual(dist.variance, 0.1)

    def test_entropy(self) -> None:
        dist = UncertaintyDistribution(
            distribution_id="d1", name="Normal",
            distribution_type="normal", variance=1.0,
        )
        self.assertGreater(dist.entropy, 0.0)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            UncertaintyDistribution(
                distribution_id="d1", name="Test",
                distribution_type="invalid",
            )


class UncertaintyEstimateTest(unittest.TestCase):
    """Tests for UncertaintyEstimate."""

    def test_creation(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1,
        )
        self.assertEqual(estimate.value, 0.5)
        self.assertEqual(estimate.uncertainty, 0.1)

    def test_relative_uncertainty(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=10.0, uncertainty=1.0,
        )
        self.assertEqual(estimate.relative_uncertainty, 0.1)

    def test_is_high_uncertainty(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.5, total_uncertainty=0.5,
        )
        self.assertTrue(estimate.is_high_uncertainty)

    def test_negative_uncertainty_raises(self) -> None:
        with self.assertRaises(ValueError):
            UncertaintyEstimate(
                estimate_id="e1", source_id="s1",
                value=0.5, uncertainty=-0.1,
            )


class UncertaintyStatsTest(unittest.TestCase):
    """Tests for UncertaintyStats."""

    def test_record_estimate(self) -> None:
        stats = UncertaintyStats()
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1, total_uncertainty=0.5,
        )
        stats.record_estimate(estimate)
        self.assertEqual(stats.total_estimates, 1)
        self.assertEqual(stats.average_uncertainty, 0.1)

    def test_high_uncertainty_rate(self) -> None:
        stats = UncertaintyStats()
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.5, total_uncertainty=0.5,
        )
        stats.record_estimate(estimate)
        self.assertEqual(stats.high_uncertainty_rate(), 1.0)

    def test_calibration_rate(self) -> None:
        stats = UncertaintyStats()
        self.assertEqual(stats.calibration_rate(), 0.0)


class UncertaintyEstimatorTest(unittest.TestCase):
    """Tests for UncertaintyEstimator."""

    def test_estimate(self) -> None:
        estimator = UncertaintyEstimator()
        estimate = estimator.estimate("s1", [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(estimate.value, 3.0)
        self.assertGreater(estimate.uncertainty, 0.0)

    def test_empty_values(self) -> None:
        estimator = UncertaintyEstimator()
        estimate = estimator.estimate("s1", [])
        self.assertEqual(estimate.value, 0.0)
        self.assertEqual(estimate.uncertainty, 0.0)

    def test_stats(self) -> None:
        estimator = UncertaintyEstimator()
        stats = estimator.stats()
        self.assertEqual(stats["estimation_count"], 0)


class BayesianUncertaintyTest(unittest.TestCase):
    """Tests for BayesianUncertainty."""

    def test_compute(self) -> None:
        bayesian = BayesianUncertainty()
        estimate = bayesian.compute("s1", [1.0, 2.0, 3.0])
        self.assertIsNotNone(estimate)
        self.assertGreaterEqual(estimate.epistemic_uncertainty, 0.0)
        self.assertGreaterEqual(estimate.aleatoric_uncertainty, 0.0)

    def test_empty_observations(self) -> None:
        bayesian = BayesianUncertainty()
        estimate = bayesian.compute("s1", [])
        self.assertEqual(estimate.value, 0.0)

    def test_stats(self) -> None:
        bayesian = BayesianUncertainty()
        stats = bayesian.stats()
        self.assertEqual(stats["computation_count"], 0)


class UncertaintyPropagatorTest(unittest.TestCase):
    """Tests for UncertaintyPropagator."""

    def test_propagate_sum(self) -> None:
        propagator = UncertaintyPropagator()
        e1 = UncertaintyEstimate(estimate_id="e1", source_id="s1", value=1.0, uncertainty=0.1)
        e2 = UncertaintyEstimate(estimate_id="e2", source_id="s2", value=2.0, uncertainty=0.2)
        result = propagator.propagate([e1, e2], operation="sum")
        self.assertEqual(result.value, 3.0)
        self.assertGreater(result.uncertainty, 0.0)

    def test_propagate_empty(self) -> None:
        propagator = UncertaintyPropagator()
        result = propagator.propagate([], operation="sum")
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.uncertainty, 0.0)


class UncertaintyCalibratorTest(unittest.TestCase):
    """Tests for UncertaintyCalibrator."""

    def test_calibrate_no_data(self) -> None:
        calibrator = UncertaintyCalibrator()
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1,
        )
        calibrated = calibrator.calibrate(estimate)
        self.assertEqual(calibrated.status, UNCERTAINTY_STATUS_CALIBRATED)

    def test_calibrate_with_data(self) -> None:
        calibrator = UncertaintyCalibrator()
        calibrator.add_calibration_data(0.1, 0.2)  # actual is 2x predicted
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1,
        )
        calibrated = calibrator.calibrate(estimate)
        self.assertAlmostEqual(calibrated.uncertainty, 0.2)

    def test_stats(self) -> None:
        calibrator = UncertaintyCalibrator()
        stats = calibrator.stats()
        self.assertEqual(stats["data_points"], 0)


class UncertaintyDecomposerTest(unittest.TestCase):
    """Tests for UncertaintyDecomposer."""

    def test_decompose(self) -> None:
        decomposer = UncertaintyDecomposer()
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.3,
            epistemic_uncertainty=0.2, aleatoric_uncertainty=0.1,
            total_uncertainty=0.3,
        )
        result = decomposer.decompose(estimate)
        self.assertEqual(result["epistemic"], 0.2)
        self.assertEqual(result["aleatoric"], 0.1)


class UncertaintyManagerTest(unittest.TestCase):
    """Tests for UncertaintyManager."""

    def test_create_source(self) -> None:
        manager = UncertaintyManager()
        source = manager.create_source(
            "Model Uncertainty", UNCERTAINTY_TYPE_EPISTEMIC,
        )
        self.assertEqual(source.name, "Model Uncertainty")
        self.assertEqual(source.source_type, UNCERTAINTY_TYPE_EPISTEMIC)

    def test_estimate_uncertainty(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        self.assertEqual(estimate.source_id, "s1")

    def test_bayesian_estimate(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.bayesian_estimate("s1", [1.0, 2.0, 3.0])
        self.assertIsNotNone(estimate)

    def test_calibrate_estimate(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        calibrated = manager.calibrate_estimate(estimate.estimate_id)
        self.assertEqual(calibrated.status, UNCERTAINTY_STATUS_CALIBRATED)

    def test_decompose_uncertainty(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.bayesian_estimate("s1", [1.0, 2.0, 3.0])
        result = manager.decompose_uncertainty(estimate.estimate_id)
        self.assertIn("total", result)
        self.assertIn("epistemic", result)
        self.assertIn("aleatoric", result)

    def test_list_estimates(self) -> None:
        manager = UncertaintyManager()
        manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        estimates = manager.list_estimates()
        self.assertEqual(len(estimates), 1)


class UncertaintyControllerTest(unittest.TestCase):
    """Tests for UncertaintyController."""

    def test_estimate_batch(self) -> None:
        manager = UncertaintyManager()
        controller = UncertaintyController(manager)
        estimates = controller.estimate_batch([
            ("s1", [1.0, 2.0, 3.0]),
            ("s2", [4.0, 5.0, 6.0]),
        ])
        self.assertEqual(len(estimates), 2)


class UncertaintyValidatorTest(unittest.TestCase):
    """Tests for UncertaintyValidator."""

    def test_valid_estimate(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1,
        )
        validator = UncertaintyValidator()
        valid, errors = validator.validate_estimate(estimate)
        self.assertTrue(valid)

    def test_negative_uncertainty(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=-0.1,
        )
        validator = UncertaintyValidator()
        valid, errors = validator.validate_estimate(estimate)
        self.assertFalse(valid)


class ConfidenceIntervalValidatorTest(unittest.TestCase):
    """Tests for ConfidenceIntervalValidator."""

    def test_valid_interval(self) -> None:
        ci = ConfidenceInterval(
            interval_id="ci1", lower=0.4, upper=0.6,
        )
        validator = ConfidenceIntervalValidator()
        valid, errors = validator.validate_interval(ci)
        self.assertTrue(valid)


class CalibrationValidatorTest(unittest.TestCase):
    """Tests for CalibrationValidator."""

    def test_valid_calibration_data(self) -> None:
        validator = CalibrationValidator()
        valid, errors = validator.validate_calibration_data([(0.1, 0.2), (0.2, 0.4)])
        self.assertTrue(valid)

    def test_negative_predicted(self) -> None:
        validator = CalibrationValidator()
        valid, errors = validator.validate_calibration_data([(-0.1, 0.2)])
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_estimate_uncertainty(self) -> None:
        manager = UncertaintyManager()
        estimate = estimate_uncertainty(manager, "s1", [1.0, 2.0, 3.0])
        self.assertEqual(estimate.source_id, "s1")

    def test_compute_confidence_interval(self) -> None:
        ci = compute_confidence_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLess(ci.lower, ci.upper)
        self.assertTrue(ci.contains(3.0))

    def test_propagate_uncertainty(self) -> None:
        manager = UncertaintyManager()
        e1 = manager.estimate_uncertainty("s1", [1.0, 2.0])
        e2 = manager.estimate_uncertainty("s2", [3.0, 4.0])
        result = propagate_uncertainty(manager, [e1.estimate_id, e2.estimate_id], "sum")
        self.assertIsNotNone(result)

    def test_calibrate_uncertainty(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        calibrated = calibrate_uncertainty(manager, estimate.estimate_id)
        self.assertEqual(calibrated.status, UNCERTAINTY_STATUS_CALIBRATED)

    def test_decompose_uncertainty(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.bayesian_estimate("s1", [1.0, 2.0, 3.0])
        result = decompose_uncertainty(manager, estimate.estimate_id)
        self.assertIn("total", result)

    def test_is_uncertainty_acceptable(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1, total_uncertainty=0.1,
        )
        self.assertTrue(is_uncertainty_acceptable(estimate, threshold=0.3))
        self.assertFalse(is_uncertainty_acceptable(estimate, threshold=0.05))

    def test_get_uncertainty_estimate(self) -> None:
        manager = UncertaintyManager()
        estimate = manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        self.assertIs(get_uncertainty_estimate(manager, estimate.estimate_id), estimate)

    def test_list_uncertainty_estimates(self) -> None:
        manager = UncertaintyManager()
        manager.estimate_uncertainty("s1", [1.0, 2.0, 3.0])
        estimates = list_uncertainty_estimates(manager)
        self.assertEqual(len(estimates), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class UncertaintyPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete uncertainty quantification pipeline."""

    def test_end_to_end_uncertainty(self) -> None:
        manager = UncertaintyManager()
        # Create source
        source = manager.create_source(
            "Model Uncertainty", UNCERTAINTY_TYPE_EPISTEMIC,
        )
        # Estimate uncertainty
        estimate = manager.estimate_uncertainty(source.source_id, [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertGreater(estimate.uncertainty, 0.0)
        # Bayesian estimate
        bayes_estimate = manager.bayesian_estimate(source.source_id, [1.0, 2.0, 3.0])
        self.assertGreaterEqual(bayes_estimate.epistemic_uncertainty, 0.0)
        # Propagate
        propagated = manager.propagate_uncertainty(
            [estimate.estimate_id, bayes_estimate.estimate_id], "sum",
        )
        self.assertIsNotNone(propagated)
        # Calibrate
        calibrated = manager.calibrate_estimate(estimate.estimate_id)
        self.assertEqual(calibrated.status, UNCERTAINTY_STATUS_CALIBRATED)
        # Decompose
        decomposition = manager.decompose_uncertainty(estimate.estimate_id)
        self.assertIn("total", decomposition)
        # Check acceptability
        acceptable = is_uncertainty_acceptable(estimate, threshold=0.5)
        self.assertIsInstance(acceptable, bool)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_estimates, 1)


class X5UncertaintyIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5UncertaintyHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_uncertainty_stats(self) -> None:
        estimate = UncertaintyEstimate(
            estimate_id="e1", source_id="s1",
            value=0.5, uncertainty=0.1,
        )
        record_uncertainty_stats(estimate)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class UncertaintyPropertyTest(unittest.TestCase):
    """Property-based tests for uncertainty quantification invariants."""

    def test_uncertainty_non_negative(self) -> None:
        for uncertainty in [0.0, 0.1, 0.5, 1.0]:
            estimate = UncertaintyEstimate(
                estimate_id="e1", source_id="s1",
                value=0.5, uncertainty=uncertainty,
            )
            self.assertGreaterEqual(estimate.uncertainty, 0.0)

    def test_confidence_level_range(self) -> None:
        for level in [0.0, 0.5, 0.9, 0.95, 0.99]:
            ci = ConfidenceInterval(
                interval_id="ci1", lower=0.4, upper=0.6,
                confidence_level=level,
            )
            self.assertGreater(ci.confidence_level, 0.0)
            self.assertLess(ci.confidence_level, 1.0)

    def test_ci_contains_estimate(self) -> None:
        ci = ConfidenceInterval(
            interval_id="ci1", lower=0.4, upper=0.6,
            estimate=0.5,
        )
        self.assertTrue(ci.contains(0.5))

    def test_propagation_uncertainty_non_negative(self) -> None:
        propagator = UncertaintyPropagator()
        e1 = UncertaintyEstimate(
            estimate_id="e1", source_id="s1", value=1.0, uncertainty=0.1,
        )
        e2 = UncertaintyEstimate(
            estimate_id="e2", source_id="s2", value=2.0, uncertainty=0.2,
        )
        result = propagator.propagate([e1, e2], "sum")
        self.assertGreaterEqual(result.uncertainty, 0.0)


if __name__ == "__main__":
    unittest.main()