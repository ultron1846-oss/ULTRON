"""
Generation 5 — Uncertainty-based refusal.

Refuses to answer when thinking quality falls below a configurable threshold,
rather than producing a confidently wrong response.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "RefusalDecision",
    "RefusalManager",
    "UncertaintyRefuser",
    "should_refuse",
    "refuse_with_reason",
    "auto_tune_threshold",
]


@dataclass
class RefusalDecision:
    refused: bool
    reason: str
    category: str
    threshold: float
    quality_score: float
    confidence: float
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "refused": self.refused,
            "reason": self.reason,
            "category": self.category,
            "threshold": self.threshold,
            "quality_score": self.quality_score,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
        }


@dataclass
class RefusalStats:
    total_requests: int = 0
    refused_requests: int = 0
    uncertainty_refusals: int = 0
    safety_refusals: int = 0
    quality_refusals: int = 0
    refusal_rate: float = 0.0
    avg_quality_score: float = 0.0
    threshold_history: list[float] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        if self.total_requests == 0:
            return 1.0
        return 1.0 - self.refusal_rate


class RefusalManager:
    def __init__(
        self,
        default_threshold: float = 0.4,
        min_threshold: float = 0.0,
        max_threshold: float = 1.0,
        auto_tune: bool = True,
        target_coverage: float = 0.85,
    ) -> None:
        if not 0.0 <= default_threshold <= 1.0:
            raise LMError("default_threshold must be in [0, 1]")
        self.default_threshold = default_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.auto_tune = auto_tune
        self.target_coverage = target_coverage
        self.stats = RefusalStats()
        self._decision_history: list[RefusalDecision] = []

    def evaluate(
        self,
        quality_score: float,
        thinking_text: str = "",
        safety_refusal: bool = False,
        safety_category: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> RefusalDecision:
        self.stats.total_requests += 1
        eff_threshold = threshold if threshold is not None else self.default_threshold
        if self.auto_tune:
            eff_threshold = self._auto_tune_threshold(eff_threshold)

        if safety_refusal:
            d = RefusalDecision(
                refused=True,
                reason=f"safety: {safety_category or 'harmful content'} detected",
                category="safety",
                threshold=eff_threshold,
                quality_score=quality_score,
                confidence=0.0,
            )
            self.stats.safety_refusals += 1
            self.stats.refused_requests += 1
            self._record(d)
            return d

        if quality_score < eff_threshold:
            d = RefusalDecision(
                refused=True,
                reason="insufficient confidence: thinking quality below threshold",
                category="uncertainty",
                threshold=eff_threshold,
                quality_score=quality_score,
                confidence=quality_score,
            )
            self.stats.uncertainty_refusals += 1
            self.stats.refused_requests += 1
            self._record(d)
            return d

        if quality_score < eff_threshold + 0.1:
            d = RefusalDecision(
                refused=False,
                reason="quality warning: thinking quality marginal",
                category="quality",
                threshold=eff_threshold,
                quality_score=quality_score,
                confidence=quality_score,
            )
            self.stats.quality_refusals += 1
            self._record(d)
            return d

        d = RefusalDecision(
            refused=False, reason="", category="none",
            threshold=eff_threshold, quality_score=quality_score,
            confidence=quality_score,
        )
        self._record(d)
        return d

    def _auto_tune_threshold(self, current: float) -> float:
        if len(self._decision_history) < 10:
            return current
        recent = self._decision_history[-50:]
        refused = sum(1 for d in recent if d.refused)
        coverage = 1.0 - refused / len(recent)
        if coverage < self.target_coverage - 0.05:
            return max(self.min_threshold, current - 0.05)
        if coverage > self.target_coverage + 0.05:
            return min(self.max_threshold, current + 0.05)
        return current

    def _record(self, decision: RefusalDecision) -> None:
        self._decision_history.append(decision)
        if self.stats.total_requests > 0:
            self.stats.refusal_rate = self.stats.refused_requests / self.stats.total_requests
        if self._decision_history:
            self.stats.avg_quality_score = sum(d.quality_score for d in self._decision_history) / len(self._decision_history)
        self.stats.threshold_history.append(decision.threshold)
        if len(self.stats.threshold_history) > 1000:
            self.stats.threshold_history = self.stats.threshold_history[-1000:]

    def should_refuse(self, quality_score: float, threshold: Optional[float] = None) -> bool:
        eff = threshold if threshold is not None else self.default_threshold
        return quality_score < eff

    def refuse_with_reason(self, quality_score: float, threshold: Optional[float] = None) -> str:
        eff = threshold if threshold is not None else self.default_threshold
        if quality_score < eff:
            return f"I don't have enough information to answer reliably (quality {quality_score:.2f} < threshold {eff:.2f})."
        return ""

    def get_stats(self) -> RefusalStats:
        return self.stats

    def reset_stats(self) -> None:
        self.stats = RefusalStats()
        self._decision_history.clear()


class UncertaintyRefuser:
    def __init__(self, threshold: float = 0.4) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise LMError("threshold must be in [0, 1]")
        self.threshold = threshold

    def should_refuse(self, quality_score: float) -> bool:
        return quality_score < self.threshold

    def refusal_reason(self, quality_score: float) -> str:
        if quality_score < self.threshold:
            return f"I don't know. Quality score {quality_score:.2f} < threshold {self.threshold:.2f}."
        return ""

    def __call__(self, quality_score: float) -> RefusalDecision:
        refused = self.should_refuse(quality_score)
        return RefusalDecision(
            refused=refused,
            reason=self.refusal_reason(quality_score),
            category="uncertainty" if refused else "none",
            threshold=self.threshold,
            quality_score=quality_score,
            confidence=quality_score,
        )


def should_refuse(quality_score: float, threshold: float = 0.4) -> bool:
    return quality_score < threshold


def refuse_with_reason(quality_score: float, threshold: float = 0.4) -> str:
    if quality_score < threshold:
        return f"I don't have enough information to answer reliably (quality {quality_score:.2f} < threshold {threshold:.2f})."
    return ""


def auto_tune_threshold(
    current: float,
    refusal_rate: float,
    target_coverage: float = 0.85,
    min_threshold: float = 0.0,
    max_threshold: float = 1.0,
) -> float:
    coverage = 1.0 - refusal_rate
    if coverage < target_coverage - 0.05:
        return max(min_threshold, current - 0.05)
    if coverage > target_coverage + 0.05:
        return min(max_threshold, current + 0.05)
    return current
