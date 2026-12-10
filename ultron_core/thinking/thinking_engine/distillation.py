"""
Knowledge distillation engine for the thinking engine.

Provides distillation configuration, teacher-student prediction tracking,
temperature scaling, and soft target management with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TeacherPrediction:
    """A prediction from the teacher model."""

    prediction_id: str = ""
    input_text: str = ""
    output_text: str = ""
    logits: list[float] = field(default_factory=list)
    temperature: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "logits": self.logits,
            "temperature": self.temperature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeacherPrediction":
        return cls(
            prediction_id=data.get("prediction_id", ""),
            input_text=data.get("input_text", ""),
            output_text=data.get("output_text", ""),
            logits=data.get("logits", []),
            temperature=data.get("temperature", 3.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TeacherPrediction):
            return NotImplemented
        return self.prediction_id == other.prediction_id

    def __hash__(self) -> int:
        return hash(self.prediction_id)

    def __str__(self) -> str:
        return f"TeacherPrediction(temp={self.temperature})"


@dataclass
class DistillationResult:
    """Result of knowledge distillation."""

    teacher_model: Optional[str] = None
    temperature: float = 3.0
    alpha: float = 0.5
    enable_soft_targets: bool = True
    distillation_steps: int = 1000
    enable_feature_distillation: bool = False
    kl_divergence: Optional[float] = None
    cross_entropy: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "teacher_model": self.teacher_model,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "enable_soft_targets": self.enable_soft_targets,
            "distillation_steps": self.distillation_steps,
            "enable_feature_distillation": self.enable_feature_distillation,
            "kl_divergence": self.kl_divergence,
            "cross_entropy": self.cross_entropy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DistillationResult":
        return cls(
            teacher_model=data.get("teacher_model"),
            temperature=data.get("temperature", 3.0),
            alpha=data.get("alpha", 0.5),
            enable_soft_targets=data.get("enable_soft_targets", True),
            distillation_steps=data.get("distillation_steps", 1000),
            enable_feature_distillation=data.get("enable_feature_distillation", False),
            kl_divergence=data.get("kl_divergence"),
            cross_entropy=data.get("cross_entropy"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DistillationResult):
            return NotImplemented
        return self.alpha == other.alpha

    def __hash__(self) -> int:
        return hash(self.alpha)

    def __str__(self) -> str:
        return f"DistillationResult(teacher={self.teacher_model}, alpha={self.alpha})"


__all__ = [
    "TeacherPrediction",
    "DistillationResult",
]