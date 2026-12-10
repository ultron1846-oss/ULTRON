"""
Generation 11 — Adaptive thinking temperature.

Adaptive reasoning budget by problem difficulty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "DifficultyScore",
    "AdaptiveThinkingController",
    "score_difficulty",
    "map_difficulty_to_budget",
    "adapt_thinking_params",
]


@dataclass(frozen=True)
class DifficultyScore:
    score: float
    length_component: float
    operator_component: float
    nesting_component: float
    domain_component: float
    band: str

    @property
    def is_simple(self) -> bool:
        return self.score < 0.3

    @property
    def is_complex(self) -> bool:
        return self.score >= 0.6


class AdaptiveThinkingController:
    MIN_BUDGET = 8
    MAX_BUDGET = 512
    BANDS = [
        (0.0, 0.3, 32, 0.2, "simple"),
        (0.3, 0.6, 64, 0.5, "moderate"),
        (0.6, 0.8, 128, 0.8, "complex"),
        (0.8, 1.0, 256, 1.0, "very_complex"),
    ]

    def __init__(
        self,
        enabled: bool = True,
        min_budget: int = MIN_BUDGET,
        max_budget: int = MAX_BUDGET,
        caller_budget_takes_precedence: bool = True,
    ) -> None:
        self.enabled = enabled
        self.min_budget = min_budget
        self.max_budget = max_budget
        self.caller_budget_takes_precedence = caller_budget_takes_precedence
        self._adaptation_count = 0

    def adapt(
        self,
        prompt_text: str,
        requested_budget: Optional[int] = None,
        requested_temperature: Optional[float] = None,
        difficulty_override: Optional[float] = None,
    ):
        self._adaptation_count += 1
        if difficulty_override is not None:
            if not 0.0 <= difficulty_override <= 1.0:
                raise LMError("difficulty_override must be in [0, 1]")
            difficulty = difficulty_override
        else:
            difficulty = score_difficulty(prompt_text)

        band = self._band_for_score(difficulty)
        base_budget, base_temp = self._band_params(band)

        adapted_budget = requested_budget if (requested_budget is not None and self.caller_budget_takes_precedence) else base_budget
        adapted_temperature = requested_temperature if requested_temperature is not None else base_temp

        adapted_budget = max(self.min_budget, min(self.max_budget, adapted_budget))
        adapted_temperature = max(0.0, min(1.5, adapted_temperature))

        if requested_budget is not None and not self.caller_budget_takes_precedence:
            adapted_budget = min(adapted_budget, requested_budget)

        return adapted_budget, adapted_temperature, DifficultyScore(
            score=difficulty,
            length_component=0.0,
            operator_component=0.0,
            nesting_component=0.0,
            domain_component=0.0,
            band=band,
        )

    def _band_for_score(self, score: float) -> str:
        for min_s, max_s, _, _, band in self.BANDS:
            if min_s <= score < max_s or (min_s <= score <= max_s and max_s == 1.0):
                return band
        return "very_complex"

    def _band_params(self, band: str):
        for _, _, budget, temp, b in self.BANDS:
            if b == band:
                return budget, temp
        return 256, 1.0

    def adaptation_count(self) -> int:
        return self._adaptation_count


def score_difficulty(prompt_text: str) -> float:
    score = 0.0
    score += min(0.3, len(prompt_text) / 500 * 0.3)
    ops = len(re.findall(r"[+\-*/=<>]", prompt_text))
    score += min(0.3, ops / 20 * 0.3)
    depth = 0
    cur = 0
    for ch in prompt_text:
        if ch in "([{":
            cur += 1
            depth = max(depth, cur)
        elif ch in ")]}":
            cur = max(0, cur - 1)
    score += min(0.2, depth / 5 * 0.2)
    if re.search(r"\b(solve|equation|algebra)\b", prompt_text, re.I):
        score += 0.1
    if re.search(r"\b(if|then|all|some|every|implies|therefore)\b", prompt_text, re.I):
        score += 0.1
    return min(1.0, score)


def map_difficulty_to_budget(difficulty: float):
    if difficulty < 0.3:
        return 32, 0.2
    if difficulty < 0.6:
        return 64, 0.5
    if difficulty < 0.8:
        return 128, 0.8
    return 256, 1.0


def adapt_thinking_params(
    prompt_text: str,
    budget: Optional[int] = None,
    temperature: Optional[float] = None,
    difficulty_override: Optional[float] = None,
):
    controller = AdaptiveThinkingController()
    return controller.adapt(
        prompt_text,
        requested_budget=budget,
        requested_temperature=temperature,
        difficulty_override=difficulty_override,
    )
