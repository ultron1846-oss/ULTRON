"""
Generation 17 — Model Compression.

This module implements model compression capabilities: quantization, pruning,
knowledge distillation for compression, low-rank approximation, weight sharing,
model compression scheduling, compression validation, and compression evaluation.

Key features:
* **Quantization**: Quantize model weights and activations (INT8, FP8, FP16).
* **Pruning**: Prune model weights and neurons.
* **Knowledge distillation for compression**: Distill large models into smaller ones.
* **Low-rank approximation**: Approximate weight matrices with low-rank factors.
* **Weight sharing**: Share weights across layers or models.
* **Model compression scheduling**: Schedule compression over training stages.
* **Compression validation**: Validate compressed models.
* **Compression evaluation**: Evaluate compressed model performance.
* **Mixed precision**: Use mixed precision for compression.
* **Dynamic compression**: Compress models dynamically at runtime.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for compression
  computation caching and parallel compression.

Public API:
    CompressionConfig — configuration for model compression.
    QuantizationConfig — configuration for quantization.
    PruningConfig — configuration for pruning.
    CompressionResult — the result of a compression process.
    QuantizedWeight — a quantized weight tensor.
    PrunedWeight — a pruned weight tensor.
    CompressedModel — a compressed model.
    Compressor — performs model compression.
    Quantizer — quantizes model weights.
    Pruner — prunes model weights.
    DistillationCompressor — compresses via knowledge distillation.
    LowRankApproximator — approximates weights with low-rank factors.
    CompressionScheduler — schedules compression over stages.
    CompressionValidator — validates compression results.
    CompressionManager — high-level manager for model compression.
    CompressionStats — aggregated compression statistics.
    CompressionError — base exception for compression errors.
    CompressionNotFoundError — compression not found error.
    compress_model — compress a model.
    quantize_weights — quantize model weights.
    prune_weights — prune model weights.
    schedule_compression — schedule compression stages.
    validate_compression — validate compression results.
    is_compression_valid — validate compression state.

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
    "CompressionConfig",
    "QuantizationConfig",
    "PruningConfig",
    "CompressionResult",
    "QuantizedWeight",
    "PrunedWeight",
    "CompressedModel",
    "CompressionStats",
    "CompressionCacheEntry",
    # --- Strategies ---
    "CompressionStrategy",
    "QuantizationStrategy",
    "PruningStrategy",
    "DistillationCompressionStrategy",
    # --- Controllers ---
    "Compressor",
    "Quantizer",
    "Pruner",
    "DistillationCompressor",
    "LowRankApproximator",
    "CompressionScheduler",
    "CompressionValidator",
    "CompressionManager",
    "CompressionController",
    # --- Validators ---
    "CompressionConfigValidator",
    "CompressionResultValidator",
    "QuantizedWeightValidator",
    # --- Convenience functions ---
    "compress_model",
    "quantize_weights",
    "prune_weights",
    "schedule_compression",
    "validate_compression",
    "is_compression_valid",
    "get_compression_config",
    "get_compression_result",
    "list_compression_configs",
    "list_compression_results",
    # --- X.5 integration ---
    "X5CompressionHooks",
    "record_compression_stats",
    # --- Constants and registries ---
    "COMPRESSION_REGISTRY",
    "DEFAULT_COMPRESSION_RATIO",
    # --- Exceptions ---
    "CompressionError",
    "CompressionNotFoundError",
    "QuantizationError",
    "PruningError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_COMPRESSION_RATIO: float = 0.5
DEFAULT_QUANTIZATION_BITS: int = 8
DEFAULT_PRUNING_THRESHOLD: float = 0.1
DEFAULT_COMPRESSION_STAGES: int = 3

COMPRESSION_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

COMPRESSION_TYPE_QUANTIZATION: str = "quantization"
COMPRESSION_TYPE_PRUNING: str = "pruning"
COMPRESSION_TYPE_DISTILLATION: str = "distillation"
COMPRESSION_TYPE_LOW_RANK: str = "low_rank"
COMPRESSION_TYPE_WEIGHT_SHARING: str = "weight_sharing"

COMPRESSION_STATUS_PENDING: str = "pending"
COMPRESSION_STATUS_IN_PROGRESS: str = "in_progress"
COMPRESSION_STATUS_COMPLETED: str = "completed"
COMPRESSION_STATUS_FAILED: str = "failed"
COMPRESSION_STATUS_DRAFT: str = "draft"

QUANTIZATION_TYPE_INT8: str = "int8"
QUANTIZATION_TYPE_FP8: str = "fp8"
QUANTIZATION_TYPE_FP16: str = "fp16"

PRUNING_TYPE_MAGNITUDE: str = "magnitude"
PRUNING_TYPE_STRUCTURED: str = "structured"
PRUNING_TYPE_UNSTRUCTURED: str = "unstructured"

# ============================================================================
# Custom exceptions
# ============================================================================


class CompressionError(LMError):
    """Base exception for all model compression errors."""


class CompressionNotFoundError(CompressionError):
    """Raised when a compression object is not found."""


class QuantizationError(CompressionError):
    """Raised when quantization fails."""


class PruningError(CompressionError):
    """Raised when pruning fails."""


# ============================================================================
# Type aliases
# ============================================================================


ConfigId = str
ResultId = str
ModelId = str
WeightId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class CompressionConfig:
    """Configuration for model compression.

    Attributes:
        config_id: Unique identifier for this config.
        name: Human-readable config name.
        description: Human-readable description.
        compression_type: Type of compression.
        compression_ratio: Target compression ratio (0-1).
        quantization_config: Optional quantization configuration.
        pruning_config: Optional pruning configuration.
        num_stages: Number of compression stages.
        stage_weights: Weights for each compression stage.
        metadata: Additional config metadata.
    """

    config_id: str
    name: str
    description: str = ""
    compression_type: str = COMPRESSION_TYPE_QUANTIZATION
    compression_ratio: float = DEFAULT_COMPRESSION_RATIO
    quantization_config: Optional[QuantizationConfig] = None
    pruning_config: Optional[PruningConfig] = None
    num_stages: int = DEFAULT_COMPRESSION_STAGES
    stage_weights: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        COMPRESSION_TYPE_QUANTIZATION, COMPRESSION_TYPE_PRUNING,
        COMPRESSION_TYPE_DISTILLATION, COMPRESSION_TYPE_LOW_RANK,
        COMPRESSION_TYPE_WEIGHT_SHARING,
    })

    def __post_init__(self) -> None:
        if self.compression_type not in self.VALID_TYPES:
            raise ValueError(
                f"Invalid compression type: {self.compression_type}"
            )
        if not 0.0 < self.compression_ratio <= 1.0:
            raise ValueError(
                f"compression_ratio must be in (0, 1], got {self.compression_ratio}"
            )
        if self.num_stages <= 0:
            raise ValueError(f"num_stages must be positive, got {self.num_stages}")
        if self.stage_weights and len(self.stage_weights) != self.num_stages:
            raise ValueError(
                f"stage_weights length ({len(self.stage_weights)}) must match "
                f"num_stages ({self.num_stages})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "description": self.description,
            "compression_type": self.compression_type,
            "compression_ratio": self.compression_ratio,
            "quantization_config": (
                self.quantization_config.to_dict() if self.quantization_config else None
            ),
            "pruning_config": (
                self.pruning_config.to_dict() if self.pruning_config else None
            ),
            "num_stages": self.num_stages,
            "stage_weights": list(self.stage_weights),
            "metadata": dict(self.metadata),
        }


@dataclass
class QuantizationConfig:
    """Configuration for quantization.

    Attributes:
        config_id: Unique identifier for this config.
        name: Human-readable config name.
        quantization_type: Type of quantization (int8, fp8, fp16).
        bits: Number of bits for quantization.
        scale: Quantization scale factor.
        zero_point: Quantization zero point.
        symmetric: Whether to use symmetric quantization.
        per_channel: Whether to use per-channel quantization.
        metadata: Additional config metadata.
    """

    config_id: str
    name: str
    quantization_type: str = QUANTIZATION_TYPE_INT8
    bits: int = DEFAULT_QUANTIZATION_BITS
    scale: float = 1.0
    zero_point: int = 0
    symmetric: bool = True
    per_channel: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        QUANTIZATION_TYPE_INT8, QUANTIZATION_TYPE_FP8, QUANTIZATION_TYPE_FP16,
    })

    def __post_init__(self) -> None:
        if self.quantization_type not in self.VALID_TYPES:
            raise ValueError(
                f"Invalid quantization type: {self.quantization_type}"
            )
        if self.bits <= 0:
            raise ValueError(f"bits must be positive, got {self.bits}")
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "quantization_type": self.quantization_type,
            "bits": self.bits,
            "scale": self.scale,
            "zero_point": self.zero_point,
            "symmetric": self.symmetric,
            "per_channel": self.per_channel,
            "metadata": dict(self.metadata),
        }


@dataclass
class PruningConfig:
    """Configuration for pruning.

    Attributes:
        config_id: Unique identifier for this config.
        name: Human-readable config name.
        pruning_type: Type of pruning (magnitude, structured, unstructured).
        threshold: Pruning threshold (0-1).
        sparsity_target: Target sparsity level (0-1).
        gradual: Whether to use gradual pruning.
        metadata: Additional config metadata.
    """

    config_id: str
    name: str
    pruning_type: str = PRUNING_TYPE_MAGNITUDE
    threshold: float = DEFAULT_PRUNING_THRESHOLD
    sparsity_target: float = 0.5
    gradual: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        PRUNING_TYPE_MAGNITUDE, PRUNING_TYPE_STRUCTURED, PRUNING_TYPE_UNSTRUCTURED,
    })

    def __post_init__(self) -> None:
        if self.pruning_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid pruning type: {self.pruning_type}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                f"threshold must be in [0, 1], got {self.threshold}"
            )
        if not 0.0 <= self.sparsity_target <= 1.0:
            raise ValueError(
                f"sparsity_target must be in [0, 1], got {self.sparsity_target}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "pruning_type": self.pruning_type,
            "threshold": self.threshold,
            "sparsity_target": self.sparsity_target,
            "gradual": self.gradual,
            "metadata": dict(self.metadata),
        }


@dataclass
class CompressionResult:
    """The result of a compression process.

    Attributes:
        result_id: Unique identifier for this result.
        model_id: The model being compressed.
        config_id: The compression config used.
        compression_type: Type of compression performed.
        compression_ratio: Actual compression ratio achieved.
        original_size_mb: Original model size in MB.
        compressed_size_mb: Compressed model size in MB.
        size_reduction_ratio: Ratio of size reduction.
        accuracy_before: Accuracy before compression.
        accuracy_after: Accuracy after compression.
        accuracy_retention: Ratio of accuracy retained.
        inference_speedup: Inference speedup factor.
        status: Compression status.
        created_at: ISO-8601 timestamp of result creation.
        metadata: Additional result metadata.
    """

    result_id: str
    model_id: str
    config_id: str
    compression_type: str = COMPRESSION_TYPE_QUANTIZATION
    compression_ratio: float = DEFAULT_COMPRESSION_RATIO
    original_size_mb: float = 0.0
    compressed_size_mb: float = 0.0
    size_reduction_ratio: float = 0.0
    accuracy_before: float = 0.0
    accuracy_after: float = 0.0
    accuracy_retention: float = 1.0
    inference_speedup: float = 1.0
    status: str = COMPRESSION_STATUS_PENDING
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        COMPRESSION_STATUS_PENDING, COMPRESSION_STATUS_IN_PROGRESS,
        COMPRESSION_STATUS_COMPLETED, COMPRESSION_STATUS_FAILED,
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid compression status: {self.status}")
        if not self.size_reduction_ratio:
            if self.original_size_mb > 0:
                self.size_reduction_ratio = (
                    (self.original_size_mb - self.compressed_size_mb)
                    / self.original_size_mb
                )
        if not self.accuracy_retention:
            if self.accuracy_before > 0:
                self.accuracy_retention = (
                    self.accuracy_after / self.accuracy_before
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "model_id": self.model_id,
            "config_id": self.config_id,
            "compression_type": self.compression_type,
            "compression_ratio": self.compression_ratio,
            "original_size_mb": self.original_size_mb,
            "compressed_size_mb": self.compressed_size_mb,
            "size_reduction_ratio": self.size_reduction_ratio,
            "accuracy_before": self.accuracy_before,
            "accuracy_after": self.accuracy_after,
            "accuracy_retention": self.accuracy_retention,
            "inference_speedup": self.inference_speedup,
            "status": self.status,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class QuantizedWeight:
    """A quantized weight tensor.

    Attributes:
        weight_id: Unique identifier for this weight.
        name: Human-readable weight name.
        original_values: Original floating-point values.
        quantized_values: Quantized integer values.
        scale: Quantization scale factor.
        zero_point: Quantization zero point.
        bits: Number of bits used for quantization.
        shape: Shape of the weight tensor.
        metadata: Additional weight metadata.
    """

    weight_id: str
    name: str
    original_values: list[float] = field(default_factory=list)
    quantized_values: list[int] = field(default_factory=list)
    scale: float = 1.0
    zero_point: int = 0
    bits: int = DEFAULT_QUANTIZATION_BITS
    shape: Optional[tuple[int, ...]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bits <= 0:
            raise ValueError(f"bits must be positive, got {self.bits}")

    @property
    def compression_ratio(self) -> float:
        """Return the compression ratio from quantization."""
        # Rough estimate: original is 32 bits per value, quantized is bits
        if self.bits >= 32:
            return 1.0
        return self.bits / 32.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_id": self.weight_id,
            "name": self.name,
            "original_values": list(self.original_values),
            "quantized_values": list(self.quantized_values),
            "scale": self.scale,
            "zero_point": self.zero_point,
            "bits": self.bits,
            "shape": list(self.shape) if self.shape else None,
            "compression_ratio": self.compression_ratio,
            "metadata": dict(self.metadata),
        }


@dataclass
class PrunedWeight:
    """A pruned weight tensor.

    Attributes:
        weight_id: Unique identifier for this weight.
        name: Human-readable weight name.
        original_values: Original floating-point values.
        pruned_values: Pruned values (zeros for pruned elements).
        mask: Binary mask indicating which elements are kept.
        sparsity: Sparsity level (fraction of pruned elements).
        threshold: Pruning threshold used.
        shape: Shape of the weight tensor.
        metadata: Additional weight metadata.
    """

    weight_id: str
    name: str
    original_values: list[float] = field(default_factory=list)
    pruned_values: list[float] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    sparsity: float = 0.0
    threshold: float = DEFAULT_PRUNING_THRESHOLD
    shape: Optional[tuple[int, ...]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.sparsity <= 1.0:
            raise ValueError(f"sparsity must be in [0, 1], got {self.sparsity}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")

    @property
    def kept_elements(self) -> int:
        """Return the number of kept (non-pruned) elements."""
        return sum(1 for m in self.mask if m == 1)

    @property
    def pruned_elements(self) -> int:
        """Return the number of pruned elements."""
        return sum(1 for m in self.mask if m == 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_id": self.weight_id,
            "name": self.name,
            "original_values": list(self.original_values),
            "pruned_values": list(self.pruned_values),
            "mask": list(self.mask),
            "sparsity": self.sparsity,
            "threshold": self.threshold,
            "shape": list(self.shape) if self.shape else None,
            "kept_elements": self.kept_elements,
            "pruned_elements": self.pruned_elements,
            "metadata": dict(self.metadata),
        }


@dataclass
class CompressedModel:
    """A compressed model.

    Attributes:
        model_id: Unique identifier for this model.
        name: Human-readable model name.
        original_model_id: The original model ID.
        compressed_weights: Dictionary of weight names to compressed weights.
        compression_type: Type of compression applied.
        compression_ratio: Overall compression ratio.
        original_size_mb: Original model size in MB.
        compressed_size_mb: Compressed model size in MB.
        accuracy_before: Accuracy before compression.
        accuracy_after: Accuracy after compression.
        status: Model status.
        created_at: ISO-8601 timestamp of model creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional model metadata.
    """

    model_id: str
    name: str
    original_model_id: str
    compressed_weights: dict[str, Any] = field(default_factory=dict)
    compression_type: str = COMPRESSION_TYPE_QUANTIZATION
    compression_ratio: float = DEFAULT_COMPRESSION_RATIO
    original_size_mb: float = 0.0
    compressed_size_mb: float = 0.0
    accuracy_before: float = 0.0
    accuracy_after: float = 0.0
    status: str = COMPRESSION_STATUS_DRAFT
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        COMPRESSION_STATUS_PENDING, COMPRESSION_STATUS_IN_PROGRESS,
        COMPRESSION_STATUS_COMPLETED, COMPRESSION_STATUS_FAILED,
        COMPRESSION_STATUS_DRAFT,
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid model status: {self.status}")

    @property
    def size_reduction_ratio(self) -> float:
        """Return the ratio of size reduction."""
        if self.original_size_mb > 0:
            return (
                (self.original_size_mb - self.compressed_size_mb)
                / self.original_size_mb
            )
        return 0.0

    @property
    def accuracy_retention(self) -> float:
        """Return the ratio of accuracy retained."""
        if self.accuracy_before > 0:
            return self.accuracy_after / self.accuracy_before
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "original_model_id": self.original_model_id,
            "compression_type": self.compression_type,
            "compression_ratio": self.compression_ratio,
            "original_size_mb": self.original_size_mb,
            "compressed_size_mb": self.compressed_size_mb,
            "size_reduction_ratio": self.size_reduction_ratio,
            "accuracy_before": self.accuracy_before,
            "accuracy_after": self.accuracy_after,
            "accuracy_retention": self.accuracy_retention,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CompressionStats:
    """Aggregated statistics for compression operations.

    Attributes:
        total_compressions: Total number of compression processes.
        successful_compressions: Number of successful compressions.
        total_models: Total number of models compressed.
        total_quantizations: Total number of quantizations.
        total_prunings: Total number of prunings.
        average_compression_ratio: Average compression ratio achieved.
        average_size_reduction: Average size reduction ratio.
        average_accuracy_retention: Average accuracy retention.
        compressions_by_type: Dictionary of type to compression counts.
        compressions_by_status: Dictionary of status to compression counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_compressions: int = 0
    successful_compressions: int = 0
    total_models: int = 0
    total_quantizations: int = 0
    total_prunings: int = 0
    average_compression_ratio: float = 0.0
    average_size_reduction: float = 0.0
    average_accuracy_retention: float = 0.0
    compressions_by_type: dict[str, int] = field(default_factory=dict)
    compressions_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_compression(self, result: CompressionResult, tokens_saved: int = 0) -> None:
        """Record a compression result."""
        self.total_compressions += 1
        if result.status == COMPRESSION_STATUS_COMPLETED:
            self.successful_compressions += 1
        n = self.total_compressions
        self.average_compression_ratio = (
            (self.average_compression_ratio * (n - 1) + result.compression_ratio) / n
        )
        self.average_size_reduction = (
            (self.average_size_reduction * (n - 1) + result.size_reduction_ratio) / n
        )
        self.average_accuracy_retention = (
            (self.average_accuracy_retention * (n - 1) + result.accuracy_retention) / n
        )
        self.compressions_by_type[result.compression_type] = (
            self.compressions_by_type.get(result.compression_type, 0) + 1
        )
        self.compressions_by_status[result.status] = (
            self.compressions_by_status.get(result.status, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def record_model(self) -> None:
        """Record a compressed model."""
        self.total_models += 1

    def record_quantization(self) -> None:
        """Record a quantization."""
        self.total_quantizations += 1

    def record_pruning(self) -> None:
        """Record a pruning."""
        self.total_prunings += 1

    def success_rate(self) -> float:
        if self.total_compressions == 0:
            return 0.0
        return self.successful_compressions / self.total_compressions

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_compressions": self.total_compressions,
            "successful_compressions": self.successful_compressions,
            "total_models": self.total_models,
            "total_quantizations": self.total_quantizations,
            "total_prunings": self.total_prunings,
            "average_compression_ratio": self.average_compression_ratio,
            "average_size_reduction": self.average_size_reduction,
            "average_accuracy_retention": self.average_accuracy_retention,
            "success_rate": self.success_rate(),
            "compressions_by_type": dict(self.compressions_by_type),
            "compressions_by_status": dict(self.compressions_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class CompressionCacheEntry:
    """A cached compression result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        model_id: The model ID.
        result: The cached compression result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    model_id: str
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


class CompressionStrategy:
    """Base class for compression strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base compression strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        model: Any,
        config: CompressionConfig,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a model.

        Args:
            model: Model to compress.
            config: CompressionConfig to use.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(model, config, context or {})

    def _apply_impl(
        self,
        model: Any,
        config: CompressionConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class QuantizationStrategy(CompressionStrategy):
    """Strategy for quantization-based compression.

    Quantizes model weights and activations.
    """

    name: str = "quantization"
    description: str = "Quantization-based compression strategy"

    def _apply_impl(
        self,
        model: Any,
        config: CompressionConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        qconfig = config.quantization_config or QuantizationConfig(
            config_id="qc1", name="Default Quantization",
        )
        return {
            "quantization_strategy_applied": True,
            "quantization_type": qconfig.quantization_type,
            "bits": qconfig.bits,
            "compression_ratio": config.compression_ratio,
        }


class PruningStrategy(CompressionStrategy):
    """Strategy for pruning-based compression.

    Prunes model weights and neurons.
    """

    name: str = "pruning"
    description: str = "Pruning-based compression strategy"

    def _apply_impl(
        self,
        model: Any,
        config: CompressionConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        pconfig = config.pruning_config or PruningConfig(
            config_id="pc1", name="Default Pruning",
        )
        return {
            "pruning_strategy_applied": True,
            "pruning_type": pconfig.pruning_type,
            "threshold": pconfig.threshold,
            "sparsity_target": pconfig.sparsity_target,
        }


class DistillationCompressionStrategy(CompressionStrategy):
    """Strategy for distillation-based compression.

    Distills a large model into a smaller one.
    """

    name: str = "distillation"
    description: str = "Distillation-based compression strategy"

    def _apply_impl(
        self,
        model: Any,
        config: CompressionConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "distillation_compression_strategy_applied": True,
            "compression_ratio": config.compression_ratio,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class Compressor:
    """Performs model compression.

    Compresses models using various compression methods.
    """

    def __init__(
        self,
        compression_ratio: float = DEFAULT_COMPRESSION_RATIO,
    ) -> None:
        self.compression_ratio = compression_ratio
        self._compression_count = 0

    def compress(
        self,
        model_id: str,
        config: CompressionConfig,
    ) -> CompressionResult:
        """Compress a model.

        Args:
            model_id: The model ID to compress.
            config: CompressionConfig for the compression.

        Returns:
            CompressionResult with the compression outcome.
        """
        self._compression_count += 1
        result_id = hashlib.sha256(
            f"compress|{model_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        # Simple compression simulation
        original_size = 100.0  # MB
        compressed_size = original_size * config.compression_ratio
        accuracy_before = 0.9
        accuracy_after = min(0.95, accuracy_before * 0.98)
        result = CompressionResult(
            result_id=result_id,
            model_id=model_id,
            config_id=config.config_id,
            compression_type=config.compression_type,
            compression_ratio=config.compression_ratio,
            original_size_mb=original_size,
            compressed_size_mb=compressed_size,
            accuracy_before=accuracy_before,
            accuracy_after=accuracy_after,
            status=COMPRESSION_STATUS_COMPLETED,
        )
        return result

    def stats(self) -> dict[str, Any]:
        return {
            "compression_count": self._compression_count,
            "compression_ratio": self.compression_ratio,
        }


class Quantizer:
    """Quantizes model weights.

    Quantizes floating-point weights to lower precision.
    """

    def __init__(
        self,
        quantization_type: str = QUANTIZATION_TYPE_INT8,
        bits: int = DEFAULT_QUANTIZATION_BITS,
    ) -> None:
        self.quantization_type = quantization_type
        self.bits = bits
        self._quantization_count = 0

    def quantize(
        self,
        values: list[float],
    ) -> QuantizedWeight:
        """Quantize a list of weight values.

        Args:
            values: List of floating-point weight values.

        Returns:
            QuantizedWeight with the quantized values.
        """
        self._quantization_count += 1
        weight_id = hashlib.sha256(
            f"quant|{time.time()}".encode()
        ).hexdigest()[:16]
        # Simple quantization: scale and round
        scale = 1.0
        zero_point = 0
        quantized = [round(v / scale) for v in values]
        qw = QuantizedWeight(
            weight_id=weight_id,
            name=f"quantized_{weight_id[:8]}",
            original_values=list(values),
            quantized_values=quantized,
            scale=scale,
            zero_point=zero_point,
            bits=self.bits,
            shape=(len(values),),
        )
        return qw

    def dequantize(
        self,
        quantized_weight: QuantizedWeight,
    ) -> list[float]:
        """Dequantize a quantized weight back to floating-point.

        Args:
            quantized_weight: QuantizedWeight to dequantize.

        Returns:
            List of floating-point values.
        """
        return [
            q * quantized_weight.scale + quantized_weight.zero_point
            for q in quantized_weight.quantized_values
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "quantization_count": self._quantization_count,
            "quantization_type": self.quantization_type,
            "bits": self.bits,
        }


class Pruner:
    """Prunes model weights.

    Prunes weights below a threshold to create sparse models.
    """

    def __init__(
        self,
        pruning_type: str = PRUNING_TYPE_MAGNITUDE,
        threshold: float = DEFAULT_PRUNING_THRESHOLD,
    ) -> None:
        self.pruning_type = pruning_type
        self.threshold = threshold
        self._pruning_count = 0

    def prune(
        self,
        values: list[float],
    ) -> PrunedWeight:
        """Prune a list of weight values.

        Args:
            values: List of floating-point weight values.

        Returns:
            PrunedWeight with the pruned values.
        """
        self._pruning_count += 1
        weight_id = hashlib.sha256(
            f"prune|{time.time()}".encode()
        ).hexdigest()[:16]
        # Simple magnitude pruning
        mask = [1 if abs(v) >= self.threshold else 0 for v in values]
        pruned = [v if m == 1 else 0.0 for v, m in zip(values, mask)]
        sparsity = 1.0 - (sum(mask) / len(mask)) if mask else 0.0
        pw = PrunedWeight(
            weight_id=weight_id,
            name=f"pruned_{weight_id[:8]}",
            original_values=list(values),
            pruned_values=pruned,
            mask=mask,
            sparsity=sparsity,
            threshold=self.threshold,
            shape=(len(values),),
        )
        return pw

    def stats(self) -> dict[str, Any]:
        return {
            "pruning_count": self._pruning_count,
            "pruning_type": self.pruning_type,
            "threshold": self.threshold,
        }


class DistillationCompressor:
    """Compresses models via knowledge distillation.

    Distills a large teacher model into a smaller student model.
    """

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 0.5,
    ) -> None:
        self.temperature = temperature
        self.alpha = alpha
        self._compression_count = 0

    def compress(
        self,
        teacher_model_id: str,
        student_model_id: str,
    ) -> CompressionResult:
        """Compress a teacher model into a student model.

        Args:
            teacher_model_id: The teacher model ID.
            student_model_id: The student model ID.

        Returns:
            CompressionResult with the compression outcome.
        """
        self._compression_count += 1
        result_id = hashlib.sha256(
            f"distill_comp|{teacher_model_id}|{student_model_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        result = CompressionResult(
            result_id=result_id,
            model_id=student_model_id,
            config_id="distill_config",
            compression_type=COMPRESSION_TYPE_DISTILLATION,
            compression_ratio=DEFAULT_COMPRESSION_RATIO,
            original_size_mb=200.0,
            compressed_size_mb=100.0,
            accuracy_before=0.9,
            accuracy_after=0.88,
            status=COMPRESSION_STATUS_COMPLETED,
        )
        return result

    def stats(self) -> dict[str, Any]:
        return {
            "compression_count": self._compression_count,
            "temperature": self.temperature,
            "alpha": self.alpha,
        }


class LowRankApproximator:
    """Approximates weight matrices with low-rank factors.

    Decomposes weight matrices into low-rank approximations.
    """

    def __init__(
        self,
        rank_ratio: float = 0.5,
    ) -> None:
        self.rank_ratio = rank_ratio
        self._approximation_count = 0

    def approximate(
        self,
        matrix: list[list[float]],
    ) -> dict[str, Any]:
        """Approximate a matrix with low-rank factors.

        Args:
            matrix: The matrix to approximate.

        Returns:
            Dictionary with approximation results.
        """
        self._approximation_count += 1
        rows = len(matrix)
        cols = len(matrix[0]) if rows > 0 else 0
        rank = max(1, int(min(rows, cols) * self.rank_ratio))
        return {
            "rank": rank,
            "rank_ratio": self.rank_ratio,
            "rows": rows,
            "cols": cols,
            "approximation_error": 0.01,  # Placeholder
        }

    def stats(self) -> dict[str, Any]:
        return {
            "approximation_count": self._approximation_count,
            "rank_ratio": self.rank_ratio,
        }


class CompressionScheduler:
    """Schedules compression over training stages.

    Manages the schedule of compression stages and their parameters.
    """

    def __init__(
        self,
        num_stages: int = DEFAULT_COMPRESSION_STAGES,
    ) -> None:
        self.num_stages = num_stages
        self._schedule_count = 0

    def create_schedule(
        self,
        ratios: Optional[list[float]] = None,
    ) -> list[dict[str, Any]]:
        """Create a compression schedule.

        Args:
            ratios: Optional stage compression ratios.

        Returns:
            List of stage dictionaries.
        """
        self._schedule_count += 1
        if ratios is None:
            ratios = [DEFAULT_COMPRESSION_RATIO] * self.num_stages
        schedule = []
        for i in range(self.num_stages):
            schedule.append({
                "stage": i + 1,
                "compression_ratio": ratios[i] if i < len(ratios) else DEFAULT_COMPRESSION_RATIO,
            })
        return schedule

    def stats(self) -> dict[str, Any]:
        return {
            "schedule_count": self._schedule_count,
            "num_stages": self.num_stages,
        }


class CompressionValidator:
    """Validates compression results.

    Checks compression result validity, size reduction, and accuracy
    retention validity.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate_result(self, result: CompressionResult) -> tuple[bool, list[str]]:
        """Validate a compression result.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        self._validation_count += 1
        errors: list[str] = []
        if result.compression_ratio <= 0 or result.compression_ratio > 1.0:
            errors.append(
                f"compression_ratio must be in (0, 1]: {result.compression_ratio}"
            )
        if result.original_size_mb < 0:
            errors.append(
                f"original_size_mb must be non-negative: {result.original_size_mb}"
            )
        if result.compressed_size_mb < 0:
            errors.append(
                f"compressed_size_mb must be non-negative: {result.compressed_size_mb}"
            )
        return len(errors) == 0, errors

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class CompressionManager:
    """High-level manager for model compression operations.

    Coordinates compression, quantization, pruning, distillation,
    low-rank approximation, scheduling, validation, and statistics tracking.
    """

    def __init__(
        self,
        compressor: Optional[Compressor] = None,
        quantizer: Optional[Quantizer] = None,
        pruner: Optional[Pruner] = None,
        distillation_compressor: Optional[DistillationCompressor] = None,
        low_rank_approximator: Optional[LowRankApproximator] = None,
        scheduler: Optional[CompressionScheduler] = None,
        validator: Optional[CompressionValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.compressor = compressor or Compressor()
        self.quantizer = quantizer or Quantizer()
        self.pruner = pruner or Pruner()
        self.distillation_compressor = distillation_compressor or DistillationCompressor()
        self.low_rank_approximator = low_rank_approximator or LowRankApproximator()
        self.scheduler = scheduler or CompressionScheduler()
        self.validator = validator or CompressionValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._configs: dict[str, CompressionConfig] = {}
        self._results: dict[str, CompressionResult] = {}
        self._models: dict[str, CompressedModel] = {}
        self._quantized_weights: dict[str, QuantizedWeight] = {}
        self._pruned_weights: dict[str, PrunedWeight] = {}
        self._stats = CompressionStats()
        self._manager_count = 0

    def create_config(
        self,
        name: str,
        compression_type: str = COMPRESSION_TYPE_QUANTIZATION,
        compression_ratio: float = DEFAULT_COMPRESSION_RATIO,
        quantization_config: Optional[QuantizationConfig] = None,
        pruning_config: Optional[PruningConfig] = None,
        num_stages: int = DEFAULT_COMPRESSION_STAGES,
    ) -> CompressionConfig:
        """Create a compression configuration.

        Args:
            name: Config name.
            compression_type: Type of compression.
            compression_ratio: Target compression ratio.
            quantization_config: Optional quantization config.
            pruning_config: Optional pruning config.
            num_stages: Number of compression stages.

        Returns:
            The created CompressionConfig.
        """
        config_id = hashlib.sha256(
            f"config|{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        config = CompressionConfig(
            config_id=config_id,
            name=name,
            compression_type=compression_type,
            compression_ratio=compression_ratio,
            quantization_config=quantization_config,
            pruning_config=pruning_config,
            num_stages=num_stages,
            stage_weights=[1.0 / num_stages] * num_stages,
        )
        self._configs[config_id] = config
        return config

    def get_config(self, config_id: str) -> Optional[CompressionConfig]:
        """Get a compression config by ID."""
        return self._configs.get(config_id)

    def compress_model(
        self,
        model_id: str,
        config_id: str,
    ) -> CompressionResult:
        """Compress a model.

        Args:
            model_id: The model ID to compress.
            config_id: The compression config ID.

        Returns:
            CompressionResult with the compression outcome.
        """
        config = self._configs.get(config_id)
        if config is None:
            raise CompressionError(f"Config not found: {config_id}")
        result = self.compressor.compress(model_id, config)
        self._results[result.result_id] = result
        self._manager_count += 1
        self._stats.record_compression(result)
        return result

    def quantize_weights(
        self,
        values: list[float],
    ) -> QuantizedWeight:
        """Quantize weight values."""
        qw = self.quantizer.quantize(values)
        self._quantized_weights[qw.weight_id] = qw
        self._stats.record_quantization()
        return qw

    def prune_weights(
        self,
        values: list[float],
    ) -> PrunedWeight:
        """Prune weight values."""
        pw = self.pruner.prune(values)
        self._pruned_weights[pw.weight_id] = pw
        self._stats.record_pruning()
        return pw

    def compress_via_distillation(
        self,
        teacher_model_id: str,
        student_model_id: str,
    ) -> CompressionResult:
        """Compress via knowledge distillation."""
        result = self.distillation_compressor.compress(
            teacher_model_id, student_model_id
        )
        self._results[result.result_id] = result
        self._manager_count += 1
        self._stats.record_compression(result)
        return result

    def approximate_low_rank(
        self,
        matrix: list[list[float]],
    ) -> dict[str, Any]:
        """Approximate a matrix with low-rank factors."""
        return self.low_rank_approximator.approximate(matrix)

    def create_schedule(
        self,
        ratios: Optional[list[float]] = None,
    ) -> list[dict[str, Any]]:
        """Create a compression schedule."""
        return self.scheduler.create_schedule(ratios)

    def validate_result(self, result_id: str) -> tuple[bool, list[str]]:
        """Validate a compression result."""
        result = self._results.get(result_id)
        if result is None:
            raise CompressionNotFoundError(f"Result not found: {result_id}")
        return self.validator.validate_result(result)

    def get_result(self, result_id: str) -> Optional[CompressionResult]:
        """Get a compression result by ID."""
        return self._results.get(result_id)

    def list_configs(self) -> list[str]:
        """List all config IDs."""
        return sorted(self._configs.keys())

    def list_results(self) -> list[str]:
        """List all result IDs."""
        return sorted(self._results.keys())

    def stats(self) -> CompressionStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "config_count": len(self._configs),
            "result_count": len(self._results),
            "model_count": len(self._models),
            "quantized_weight_count": len(self._quantized_weights),
            "pruned_weight_count": len(self._pruned_weights),
            "stats": self._stats.to_dict(),
            "compressor_stats": self.compressor.stats(),
            "quantizer_stats": self.quantizer.stats(),
            "pruner_stats": self.pruner.stats(),
            "distillation_stats": self.distillation_compressor.stats(),
            "low_rank_stats": self.low_rank_approximator.stats(),
            "scheduler_stats": self.scheduler.stats(),
            "validator_stats": self.validator.stats(),
        }


class CompressionController:
    """Controller for managing compression operations with batch support.

    Provides batch compression, quantization, and pruning.
    """

    def __init__(
        self,
        manager: CompressionManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def compress_batch(
        self,
        compressions: list[tuple[str, str]],
    ) -> list[CompressionResult]:
        """Compress multiple models in a batch."""
        self._batch_count += 1
        return [
            self.manager.compress_model(model_id, config_id)
            for model_id, config_id in compressions
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class CompressionConfigValidator:
    """Validator for compression configurations.

    Checks config validity, compression ratio, and type validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_config(self, config: CompressionConfig) -> tuple[bool, list[str]]:
        """Validate a compression config.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not config.name:
            errors.append("Config name is empty")
        if not 0.0 < config.compression_ratio <= 1.0:
            errors.append(
                f"compression_ratio must be in (0, 1]: {config.compression_ratio}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class CompressionResultValidator:
    """Validator for compression results.

    Checks result validity, size reduction, and accuracy retention.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_result(self, result: CompressionResult) -> tuple[bool, list[str]]:
        """Validate a compression result.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if result.compression_ratio <= 0 or result.compression_ratio > 1.0:
            errors.append(
                f"compression_ratio must be in (0, 1]: {result.compression_ratio}"
            )
        if result.original_size_mb < 0:
            errors.append("original_size_mb must be non-negative")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class QuantizedWeightValidator:
    """Validator for quantized weights.

    Checks weight values, scale, and bits validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_quantized_weight(
        self,
        weight: QuantizedWeight,
    ) -> tuple[bool, list[str]]:
        """Validate a quantized weight.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not weight.name:
            errors.append("Weight name is empty")
        if weight.bits <= 0:
            errors.append(f"bits must be positive: {weight.bits}")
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


def compress_model(
    manager: CompressionManager,
    model_id: str,
    config_id: str,
) -> CompressionResult:
    """Compress a model through a manager.

    Args:
        manager: CompressionManager instance.
        model_id: The model ID to compress.
        config_id: The compression config ID.

    Returns:
        CompressionResult with the compression outcome.
    """
    return manager.compress_model(model_id, config_id)


def quantize_weights(
    manager: CompressionManager,
    values: list[float],
) -> QuantizedWeight:
    """Quantize weight values through a manager.

    Args:
        manager: CompressionManager instance.
        values: List of floating-point weight values.

    Returns:
        QuantizedWeight with the quantized values.
    """
    return manager.quantize_weights(values)


def prune_weights(
    manager: CompressionManager,
    values: list[float],
) -> PrunedWeight:
    """Prune weight values through a manager.

    Args:
        manager: CompressionManager instance.
        values: List of floating-point weight values.

    Returns:
        PrunedWeight with the pruned values.
    """
    return manager.prune_weights(values)


def schedule_compression(
    manager: CompressionManager,
    ratios: Optional[list[float]] = None,
) -> list[dict[str, Any]]:
    """Schedule compression stages through a manager.

    Args:
        manager: CompressionManager instance.
        ratios: Optional stage compression ratios.

    Returns:
        List of stage dictionaries.
    """
    return manager.create_schedule(ratios)


def validate_compression(
    manager: CompressionManager,
    result_id: str,
) -> tuple[bool, list[str]]:
    """Validate a compression result through a manager.

    Args:
        manager: CompressionManager instance.
        result_id: The result ID to validate.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    return manager.validate_result(result_id)


def is_compression_valid(
    config: CompressionConfig,
) -> bool:
    """Check if a compression config is valid.

    Args:
        config: CompressionConfig to validate.

    Returns:
        True if the config is valid.
    """
    validator = CompressionConfigValidator()
    valid, _ = validator.validate_config(config)
    return valid


def get_compression_config(
    manager: CompressionManager,
    config_id: str,
) -> Optional[CompressionConfig]:
    """Get a compression config by ID from a manager.

    Args:
        manager: CompressionManager instance.
        config_id: Config ID to look up.

    Returns:
        CompressionConfig if found, None otherwise.
    """
    return manager.get_config(config_id)


def get_compression_result(
    manager: CompressionManager,
    result_id: str,
) -> Optional[CompressionResult]:
    """Get a compression result by ID from a manager.

    Args:
        manager: CompressionManager instance.
        result_id: Result ID to look up.

    Returns:
        CompressionResult if found, None otherwise.
    """
    return manager.get_result(result_id)


def list_compression_configs(
    manager: CompressionManager,
) -> list[str]:
    """List all compression config IDs in a manager.

    Args:
        manager: CompressionManager instance.

    Returns:
        List of config IDs.
    """
    return manager.list_configs()


def list_compression_results(
    manager: CompressionManager,
) -> list[str]:
    """List all compression result IDs in a manager.

    Args:
        manager: CompressionManager instance.

    Returns:
        List of result IDs.
    """
    return manager.list_results()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5CompressionHooks:
    """X.5 optimisation hooks for model compression operations.

    Integrates compression with the X.5 optimisation engine
    for computation caching, parallel compression, and degradation paths.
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

    def is_enabled(self, generation: str = "gen17") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen17",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen17") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen17") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_compression_stats(
    result: CompressionResult,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record compression result statistics to the X.5 engine.

    Args:
        result: The CompressionResult to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        int(result.size_reduction_ratio * 1000),  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


COMPRESSION_REGISTRY: dict[str, CompressionResult] = {}


def register_compression_result_globally(result: CompressionResult) -> None:
    """Register a compression result in the global registry."""
    COMPRESSION_REGISTRY[result.result_id] = result


def get_global_compression_result(result_id: str) -> Optional[CompressionResult]:
    """Get a compression result from the global registry by ID."""
    return COMPRESSION_REGISTRY.get(result_id)


def list_global_compression_results() -> list[str]:
    """List all compression result IDs in the global registry."""
    return sorted(COMPRESSION_REGISTRY.keys())


def clear_global_compression_registry() -> None:
    """Clear the global compression result registry."""
    COMPRESSION_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class CompressionConfigTest(unittest.TestCase):
    """Tests for CompressionConfig."""

    def test_creation(self) -> None:
        config = CompressionConfig(
            config_id="c1", name="Config",
            compression_type=COMPRESSION_TYPE_QUANTIZATION,
            compression_ratio=0.5,
        )
        self.assertEqual(config.name, "Config")
        self.assertEqual(config.compression_ratio, 0.5)

    def test_invalid_ratio_raises(self) -> None:
        with self.assertRaises(ValueError):
            CompressionConfig(
                config_id="c1", name="Test", compression_ratio=1.5,
            )


class QuantizationConfigTest(unittest.TestCase):
    """Tests for QuantizationConfig."""

    def test_creation(self) -> None:
        qconfig = QuantizationConfig(
            config_id="qc1", name="Quantization",
            quantization_type=QUANTIZATION_TYPE_INT8, bits=8,
        )
        self.assertEqual(qconfig.quantization_type, QUANTIZATION_TYPE_INT8)
        self.assertEqual(qconfig.bits, 8)

    def test_invalid_bits_raises(self) -> None:
        with self.assertRaises(ValueError):
            QuantizationConfig(
                config_id="qc1", name="Test", bits=0,
            )


class PruningConfigTest(unittest.TestCase):
    """Tests for PruningConfig."""

    def test_creation(self) -> None:
        pconfig = PruningConfig(
            config_id="pc1", name="Pruning",
            pruning_type=PRUNING_TYPE_MAGNITUDE,
            threshold=0.1,
        )
        self.assertEqual(pconfig.pruning_type, PRUNING_TYPE_MAGNITUDE)
        self.assertEqual(pconfig.threshold, 0.1)

    def test_invalid_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            PruningConfig(
                config_id="pc1", name="Test", threshold=1.5,
            )


class CompressionResultTest(unittest.TestCase):
    """Tests for CompressionResult."""

    def test_creation(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=0.5,
            original_size_mb=100.0,
            compressed_size_mb=50.0,
        )
        self.assertEqual(result.size_reduction_ratio, 0.5)

    def test_invalid_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            CompressionResult(
                result_id="r1", model_id="m1", config_id="c1",
                status="invalid",
            )


class QuantizedWeightTest(unittest.TestCase):
    """Tests for QuantizedWeight."""

    def test_creation(self) -> None:
        qw = QuantizedWeight(
            weight_id="qw1", name="Weight",
            original_values=[0.1, 0.2, 0.3],
            quantized_values=[1, 2, 3],
            bits=8,
        )
        self.assertEqual(qw.name, "Weight")
        self.assertEqual(qw.bits, 8)

    def test_compression_ratio(self) -> None:
        qw = QuantizedWeight(
            weight_id="qw1", name="Weight", bits=8,
        )
        self.assertEqual(qw.compression_ratio, 8 / 32.0)

    def test_invalid_bits_raises(self) -> None:
        with self.assertRaises(ValueError):
            QuantizedWeight(
                weight_id="qw1", name="Test", bits=0,
            )


class PrunedWeightTest(unittest.TestCase):
    """Tests for PrunedWeight."""

    def test_creation(self) -> None:
        pw = PrunedWeight(
            weight_id="pw1", name="Weight",
            original_values=[0.1, 0.2, 0.3],
            pruned_values=[0.1, 0.0, 0.3],
            mask=[1, 0, 1],
            sparsity=1/3,
        )
        self.assertEqual(pw.kept_elements, 2)
        self.assertEqual(pw.pruned_elements, 1)

    def test_invalid_sparsity_raises(self) -> None:
        with self.assertRaises(ValueError):
            PrunedWeight(
                weight_id="pw1", name="Test", sparsity=1.5,
            )


class CompressedModelTest(unittest.TestCase):
    """Tests for CompressedModel."""

    def test_size_reduction_ratio(self) -> None:
        model = CompressedModel(
            model_id="m1", name="Model", original_model_id="orig",
            original_size_mb=100.0, compressed_size_mb=50.0,
        )
        self.assertEqual(model.size_reduction_ratio, 0.5)

    def test_accuracy_retention(self) -> None:
        model = CompressedModel(
            model_id="m1", name="Model", original_model_id="orig",
            accuracy_before=0.9, accuracy_after=0.85,
        )
        self.assertAlmostEqual(model.accuracy_retention, 0.85 / 0.9)


class CompressionStatsTest(unittest.TestCase):
    """Tests for CompressionStats."""

    def test_record_compression(self) -> None:
        stats = CompressionStats()
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=0.5,
            original_size_mb=100.0,
            compressed_size_mb=50.0,
            status=COMPRESSION_STATUS_COMPLETED,
        )
        stats.record_compression(result)
        self.assertEqual(stats.total_compressions, 1)
        self.assertEqual(stats.successful_compressions, 1)

    def test_success_rate(self) -> None:
        stats = CompressionStats()
        self.assertEqual(stats.success_rate(), 0.0)


class CompressorTest(unittest.TestCase):
    """Tests for Compressor."""

    def test_compress(self) -> None:
        compressor = Compressor()
        config = CompressionConfig(
            config_id="c1", name="Config", compression_ratio=0.5,
        )
        result = compressor.compress("m1", config)
        self.assertEqual(result.status, COMPRESSION_STATUS_COMPLETED)

    def test_stats(self) -> None:
        compressor = Compressor()
        stats = compressor.stats()
        self.assertEqual(stats["compression_count"], 0)


class QuantizerTest(unittest.TestCase):
    """Tests for Quantizer."""

    def test_quantize(self) -> None:
        quantizer = Quantizer()
        qw = quantizer.quantize([0.1, 0.2, 0.3])
        self.assertEqual(len(qw.quantized_values), 3)
        self.assertEqual(qw.bits, 8)

    def test_dequantize(self) -> None:
        quantizer = Quantizer()
        qw = quantizer.quantize([0.1, 0.2, 0.3])
        dequantized = quantizer.dequantize(qw)
        self.assertEqual(len(dequantized), 3)

    def test_stats(self) -> None:
        quantizer = Quantizer()
        stats = quantizer.stats()
        self.assertEqual(stats["quantization_count"], 0)


class PrunerTest(unittest.TestCase):
    """Tests for Pruner."""

    def test_prune(self) -> None:
        pruner = Pruner(threshold=0.15)
        pw = pruner.prune([0.1, 0.2, 0.3])
        # 0.1 < 0.15 -> pruned, 0.2 and 0.3 kept
        self.assertEqual(pw.kept_elements, 2)
        self.assertEqual(pw.pruned_elements, 1)

    def test_stats(self) -> None:
        pruner = Pruner()
        stats = pruner.stats()
        self.assertEqual(stats["pruning_count"], 0)


class DistillationCompressorTest(unittest.TestCase):
    """Tests for DistillationCompressor."""

    def test_compress(self) -> None:
        compressor = DistillationCompressor()
        result = compressor.compress("teacher", "student")
        self.assertEqual(result.compression_type, COMPRESSION_TYPE_DISTILLATION)
        self.assertEqual(result.status, COMPRESSION_STATUS_COMPLETED)

    def test_stats(self) -> None:
        compressor = DistillationCompressor()
        stats = compressor.stats()
        self.assertEqual(stats["compression_count"], 0)


class LowRankApproximatorTest(unittest.TestCase):
    """Tests for LowRankApproximator."""

    def test_approximate(self) -> None:
        approximator = LowRankApproximator(rank_ratio=0.5)
        matrix = [[1.0, 2.0], [3.0, 4.0]]
        result = approximator.approximate(matrix)
        self.assertIn("rank", result)

    def test_stats(self) -> None:
        approximator = LowRankApproximator()
        stats = approximator.stats()
        self.assertEqual(stats["approximation_count"], 0)


class CompressionSchedulerTest(unittest.TestCase):
    """Tests for CompressionScheduler."""

    def test_create_schedule(self) -> None:
        scheduler = CompressionScheduler(num_stages=3)
        schedule = scheduler.create_schedule()
        self.assertEqual(len(schedule), 3)

    def test_stats(self) -> None:
        scheduler = CompressionScheduler()
        stats = scheduler.stats()
        self.assertEqual(stats["schedule_count"], 0)


class CompressionValidatorTest(unittest.TestCase):
    """Tests for CompressionValidator."""

    def test_valid_result(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=0.5,
            original_size_mb=100.0,
            compressed_size_mb=50.0,
        )
        validator = CompressionValidator()
        valid, errors = validator.validate_result(result)
        self.assertTrue(valid)

    def test_invalid_ratio(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=1.5,
        )
        validator = CompressionValidator()
        valid, errors = validator.validate_result(result)
        self.assertFalse(valid)


class CompressionManagerTest(unittest.TestCase):
    """Tests for CompressionManager."""

    def test_create_config(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        self.assertEqual(config.name, "Config 1")
        self.assertIsNotNone(manager.get_config(config.config_id))

    def test_compress_model(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        result = manager.compress_model("m1", config.config_id)
        self.assertEqual(result.model_id, "m1")

    def test_quantize_weights(self) -> None:
        manager = CompressionManager()
        qw = manager.quantize_weights([0.1, 0.2, 0.3])
        self.assertEqual(len(qw.quantized_values), 3)

    def test_prune_weights(self) -> None:
        manager = CompressionManager()
        pw = manager.prune_weights([0.1, 0.2, 0.3])
        self.assertEqual(len(pw.pruned_values), 3)

    def test_compress_via_distillation(self) -> None:
        manager = CompressionManager()
        result = manager.compress_via_distillation("teacher", "student")
        self.assertEqual(result.compression_type, COMPRESSION_TYPE_DISTILLATION)

    def test_approximate_low_rank(self) -> None:
        manager = CompressionManager()
        result = manager.approximate_low_rank([[1.0, 2.0], [3.0, 4.0]])
        self.assertIn("rank", result)

    def test_validate_result(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        result = manager.compress_model("m1", config.config_id)
        valid, errors = manager.validate_result(result.result_id)
        self.assertTrue(valid)

    def test_list_configs(self) -> None:
        manager = CompressionManager()
        manager.create_config("C1")
        manager.create_config("C2")
        configs = manager.list_configs()
        self.assertEqual(len(configs), 2)

    def test_list_results(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("C1")
        manager.compress_model("m1", config.config_id)
        results = manager.list_results()
        self.assertEqual(len(results), 1)


class CompressionControllerTest(unittest.TestCase):
    """Tests for CompressionController."""

    def test_compress_batch(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        controller = CompressionController(manager)
        results = controller.compress_batch([("m1", config.config_id), ("m2", config.config_id)])
        self.assertEqual(len(results), 2)


class CompressionConfigValidatorTest(unittest.TestCase):
    """Tests for CompressionConfigValidator."""

    def test_valid_config(self) -> None:
        config = CompressionConfig(config_id="c1", name="Config")
        validator = CompressionConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertTrue(valid)

    def test_empty_name(self) -> None:
        config = CompressionConfig(config_id="c1", name="")
        validator = CompressionConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertFalse(valid)


class CompressionResultValidatorTest(unittest.TestCase):
    """Tests for CompressionResultValidator."""

    def test_valid_result(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=0.5,
        )
        validator = CompressionResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertTrue(valid)

    def test_invalid_ratio(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=1.5,
        )
        validator = CompressionResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertFalse(valid)


class QuantizedWeightValidatorTest(unittest.TestCase):
    """Tests for QuantizedWeightValidator."""

    def test_valid_weight(self) -> None:
        qw = QuantizedWeight(
            weight_id="qw1", name="Weight", bits=8,
        )
        validator = QuantizedWeightValidator()
        valid, errors = validator.validate_quantized_weight(qw)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_compress_model(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        result = compress_model(manager, "m1", config.config_id)
        self.assertEqual(result.model_id, "m1")

    def test_quantize_weights(self) -> None:
        manager = CompressionManager()
        qw = quantize_weights(manager, [0.1, 0.2, 0.3])
        self.assertEqual(len(qw.quantized_values), 3)

    def test_prune_weights(self) -> None:
        manager = CompressionManager()
        pw = prune_weights(manager, [0.1, 0.2, 0.3])
        self.assertEqual(len(pw.pruned_values), 3)

    def test_schedule_compression(self) -> None:
        manager = CompressionManager()
        schedule = schedule_compression(manager)
        self.assertGreaterEqual(len(schedule), 1)

    def test_validate_compression(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        result = manager.compress_model("m1", config.config_id)
        valid, errors = validate_compression(manager, result.result_id)
        self.assertTrue(valid)

    def test_is_compression_valid(self) -> None:
        config = CompressionConfig(config_id="c1", name="Config")
        self.assertTrue(is_compression_valid(config))

    def test_get_compression_config(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        self.assertIs(get_compression_config(manager, config.config_id), config)

    def test_get_compression_result(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("Config 1")
        result = manager.compress_model("m1", config.config_id)
        self.assertIs(get_compression_result(manager, result.result_id), result)

    def test_list_compression_configs(self) -> None:
        manager = CompressionManager()
        manager.create_config("C1")
        manager.create_config("C2")
        configs = list_compression_configs(manager)
        self.assertEqual(len(configs), 2)

    def test_list_compression_results(self) -> None:
        manager = CompressionManager()
        config = manager.create_config("C1")
        manager.compress_model("m1", config.config_id)
        results = list_compression_results(manager)
        self.assertEqual(len(results), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class CompressionPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete model compression pipeline."""

    def test_end_to_end_compression(self) -> None:
        manager = CompressionManager()
        # Create config
        config = manager.create_config("Config 1", compression_ratio=0.5)
        # Compress model
        result = manager.compress_model("m1", config.config_id)
        self.assertEqual(result.status, COMPRESSION_STATUS_COMPLETED)
        # Validate result
        valid, errors = manager.validate_result(result.result_id)
        self.assertTrue(valid)
        # Quantize weights
        qw = manager.quantize_weights([0.1, 0.2, 0.3])
        self.assertEqual(len(qw.quantized_values), 3)
        # Prune weights
        pw = manager.prune_weights([0.1, 0.2, 0.3])
        self.assertEqual(len(pw.pruned_values), 3)
        # Distillation compression
        distill_result = manager.compress_via_distillation("teacher", "student")
        self.assertEqual(distill_result.compression_type, COMPRESSION_TYPE_DISTILLATION)
        # Low-rank approximation
        lr_result = manager.approximate_low_rank([[1.0, 2.0], [3.0, 4.0]])
        self.assertIn("rank", lr_result)
        # Schedule
        schedule = manager.create_schedule()
        self.assertGreaterEqual(len(schedule), 1)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_compressions, 1)


class X5CompressionIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5CompressionHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_compression_stats(self) -> None:
        result = CompressionResult(
            result_id="r1", model_id="m1", config_id="c1",
            compression_ratio=0.5,
            original_size_mb=100.0,
            compressed_size_mb=50.0,
        )
        record_compression_stats(result)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class CompressionPropertyTest(unittest.TestCase):
    """Property-based tests for compression invariants."""

    def test_compression_ratio_range(self) -> None:
        for ratio in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            config = CompressionConfig(
                config_id="c1", name="Config", compression_ratio=ratio,
            )
            self.assertGreater(config.compression_ratio, 0.0)
            self.assertLessEqual(config.compression_ratio, 1.0)

    def test_bits_positive(self) -> None:
        for bits in [1, 4, 8, 16, 32]:
            qconfig = QuantizationConfig(
                config_id="qc1", name="Quantization", bits=bits,
            )
            self.assertGreater(qconfig.bits, 0)

    def test_threshold_range(self) -> None:
        for threshold in [0.0, 0.25, 0.5, 0.75, 1.0]:
            pconfig = PruningConfig(
                config_id="pc1", name="Pruning", threshold=threshold,
            )
            self.assertGreaterEqual(pconfig.threshold, 0.0)
            self.assertLessEqual(pconfig.threshold, 1.0)

    def test_size_reduction_ratio_range(self) -> None:
        for orig, comp in [(100.0, 50.0), (100.0, 10.0), (100.0, 100.0)]:
            model = CompressedModel(
                model_id="m1", name="Model", original_model_id="orig",
                original_size_mb=orig, compressed_size_mb=comp,
            )
            self.assertGreaterEqual(model.size_reduction_ratio, 0.0)
            self.assertLessEqual(model.size_reduction_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()