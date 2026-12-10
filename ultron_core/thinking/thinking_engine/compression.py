"""
Model compression engine for the thinking engine.

Provides compression configuration, sparsity tracking, quantization settings,
and gradual compression with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CompressionSpec:
    """A model compression specification."""

    spec_id: str = ""
    method: str = "pruning"  # pruning, quantization, distillation
    target_sparsity: float = 0.3
    quantization_bits: int = 8
    enable_gradual: bool = False
    enable_knowledge_distillation: bool = False
    distillation_temperature: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "method": self.method,
            "target_sparsity": self.target_sparsity,
            "quantization_bits": self.quantization_bits,
            "enable_gradual": self.enable_gradual,
            "enable_knowledge_distillation": self.enable_knowledge_distillation,
            "distillation_temperature": self.distillation_temperature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressionSpec":
        return cls(
            spec_id=data.get("spec_id", ""),
            method=data.get("method", "pruning"),
            target_sparsity=data.get("target_sparsity", 0.3),
            quantization_bits=data.get("quantization_bits", 8),
            enable_gradual=data.get("enable_gradual", False),
            enable_knowledge_distillation=data.get("enable_knowledge_distillation", False),
            distillation_temperature=data.get("distillation_temperature", 3.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompressionSpec):
            return NotImplemented
        return self.spec_id == other.spec_id

    def __hash__(self) -> int:
        return hash(self.spec_id)

    def __str__(self) -> str:
        return f"CompressionSpec(method={self.method}, sparsity={self.target_sparsity})"


@dataclass
class CompressionResult:
    """Result of model compression."""

    spec: Optional[CompressionSpec] = None
    original_size_mb: Optional[float] = None
    compressed_size_mb: Optional[float] = None
    compression_ratio: float = 1.0
    quality_retention: float = 1.0
    compression_time_seconds: Optional[float] = None

    @property
    def size_reduction_percent(self) -> float:
        if self.original_size_mb is None or self.original_size_mb == 0:
            return 0.0
        return (1.0 - self.compression_ratio) * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict() if self.spec else None,
            "original_size_mb": self.original_size_mb,
            "compressed_size_mb": self.compressed_size_mb,
            "compression_ratio": self.compression_ratio,
            "quality_retention": self.quality_retention,
            "compression_time_seconds": self.compression_time_seconds,
            "size_reduction_percent": self.size_reduction_percent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressionResult":
        return cls(
            spec=CompressionSpec.from_dict(data["spec"]) if data.get("spec") else None,
            original_size_mb=data.get("original_size_mb"),
            compressed_size_mb=data.get("compressed_size_mb"),
            compression_ratio=data.get("compression_ratio", 1.0),
            quality_retention=data.get("quality_retention", 1.0),
            compression_time_seconds=data.get("compression_time_seconds"),
        )

    def clone(self) -> "CompressionResult":
        return CompressionResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompressionResult):
            return NotImplemented
        return self.compression_ratio == other.compression_ratio

    def __hash__(self) -> int:
        return hash(self.compression_ratio)

    def __str__(self) -> str:
        return f"CompressionResult(ratio={self.compression_ratio:.2f}, quality={self.quality_retention:.2f})"


__all__ = [
    "CompressionSpec",
    "CompressionResult",
]