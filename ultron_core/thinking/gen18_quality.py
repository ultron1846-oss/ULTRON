"""
Generation 18 — Thinking quality scorer.

Scores thinking blocks 0-1 on coherence, step count, tool-use quality, claims.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Optional

from ultron_core.lm import UltronLM

__all__ = [
    "QualityBreakdown",
    "QualityScore",
    "ThinkingQualityScorer",
    "score_thinking_quality",
    "quality_tier_for_score",
]


@dataclass(frozen=True)
class QualityBreakdown:
    coherence: float
    step_count: float
    tool_use_quality: float
    claim_verification: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "coherence": round(self.coherence, 4),
            "step_count": round(self.step_count, 4),
            "tool_use_quality": round(self.tool_use_quality, 4),
            "claim_verification": round(self.claim_verification, 4),
        }


@dataclass
class QualityScore:
    score: float
    breakdown: QualityBreakdown
    tier: str
    fallback_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "breakdown": self.breakdown.to_dict(),
            "tier": self.tier,
            "fallback_triggered": self.fallback_triggered,
        }


class ThinkingQualityScorer:
    def __init__(
        self,
        cache_scores: bool = True,
        coherence_weight: float = 0.4,
        step_weight: float = 0.3,
        tool_weight: float = 0.2,
        claim_weight: float = 0.1,
        good_threshold: float = 0.7,
        acceptable_threshold: float = 0.4,
    ) -> None:
        self.cache_scores = cache_scores
        self.coherence_weight = coherence_weight
        self.step_weight = step_weight
        self.tool_weight = tool_weight
        self.claim_weight = claim_weight
        self.good_threshold = good_threshold
        self.acceptable_threshold = acceptable_threshold
        self._score_cache: dict[str, QualityScore] = {}
        self._score_count = 0

    def score(
        self,
        thinking_text: str,
        tool_calls: Optional[list[dict[str, Any]]] = None,
        claims_verified: int = 0,
        claims_total: int = 0,
    ) -> QualityScore:
        self._score_count += 1
        cache_key = hashlib.sha256(
            (thinking_text + "|" + str(claims_verified) + "|" + str(claims_total)).encode()
        ).hexdigest()[:16]
        if self.cache_scores and cache_key in self._score_cache:
            return self._score_cache[cache_key]

        tool_calls = tool_calls or []
        coherence = self._coherence_score(thinking_text)
        step_count = self._step_count_score(thinking_text)
        tool_use = self._tool_use_quality(tool_calls)
        claim_verif = claims_verified / max(1, claims_total)

        score = (
            self.coherence_weight * coherence
            + self.step_weight * step_count
            + self.tool_weight * tool_use
            + self.claim_weight * claim_verif
        )
        score = max(0.0, min(1.0, score))

        breakdown = QualityBreakdown(
            coherence=coherence,
            step_count=step_count,
            tool_use_quality=tool_use,
            claim_verification=claim_verif,
        )

        tier = quality_tier_for_score(
            score, self.good_threshold, self.acceptable_threshold
        )
        fallback = tier == "low"

        result = QualityScore(
            score=score,
            breakdown=breakdown,
            tier=tier,
            fallback_triggered=fallback,
        )

        if self.cache_scores:
            self._score_cache[cache_key] = result
        return result

    def _coherence_score(self, text: str) -> float:
        transitions = len(re.findall(
            r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently|first|second|then|finally)\b",
            text, re.I,
        ))
        return min(1.0, 0.4 + min(0.6, transitions / 5 * 0.6))

    def _step_count_score(self, text: str) -> float:
        steps = len(re.findall(
            r"\b(step|first|second|third|next|then|finally|step \d)\b",
            text, re.I,
        ))
        return min(1.0, 0.3 + min(0.7, steps / 5 * 0.7))

    def _tool_use_quality(self, tool_calls: list[dict[str, Any]]) -> float:
        if not tool_calls:
            return 0.5
        successful = sum(
            1 for c in tool_calls
            if c.get("result") and "ERROR" not in str(c.get("result", ""))
        )
        return min(1.0, successful / max(1, len(tool_calls)))

    def score_count(self) -> int:
        return self._score_count

    def clear_cache(self) -> None:
        self._score_cache.clear()


def quality_tier_for_score(
    score: float,
    good_threshold: float = 0.7,
    acceptable_threshold: float = 0.4,
) -> str:
    if score >= good_threshold:
        return "good"
    if score >= acceptable_threshold:
        return "acceptable"
    return "low"


def score_thinking_quality(
    thinking_text: str,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    claims_verified: int = 0,
    claims_total: int = 0,
    cache: bool = True,
) -> QualityScore:
    scorer = ThinkingQualityScorer(cache_scores=cache)
    return scorer.score(thinking_text, tool_calls, claims_verified, claims_total)
