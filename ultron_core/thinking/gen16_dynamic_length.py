"""
Generation 16 — Dynamic thinking length.

Early-exit thinking and dynamic budget extension.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

from ultron_core.lm import UltronLM

__all__ = [
    "DynamicThinkingController",
    "ThinkingLengthResult",
    "detect_early_exit",
    "compute_budget_extension",
    "adapt_thinking_length",
]


@dataclass
class ThinkingLengthResult:
    thinking_early_exit: bool
    thinking_budget_requested: int
    thinking_budget_used: int
    tokens_saved: int
    budget_extended: bool
    extension_amount: int
    exit_reason: str
    generation_time_ms: float


class DynamicThinkingController:
    MAX_TOTAL_BUDGET = 512
    EXTENSION_RATIO = 0.5

    def __init__(
        self,
        allow_early_exit: bool = True,
        allow_budget_extension: bool = True,
        max_total_budget: int = MAX_TOTAL_BUDGET,
        extension_ratio: float = EXTENSION_RATIO,
    ) -> None:
        self.allow_early_exit = allow_early_exit
        self.allow_budget_extension = allow_budget_extension
        self.max_total_budget = max_total_budget
        self.extension_ratio = extension_ratio
        self._control_count = 0

    def control_thinking_length(
        self,
        thinking_text: str,
        thinking_budget: int,
        thinking_tokens_used: int,
        generation_time_ms: float = 0.0,
    ) -> ThinkingLengthResult:
        self._control_count += 1
        result = ThinkingLengthResult(
            thinking_early_exit=False,
            thinking_budget_requested=thinking_budget,
            thinking_budget_used=thinking_tokens_used,
            tokens_saved=0,
            budget_extended=False,
            extension_amount=0,
            exit_reason="budget_exhausted",
            generation_time_ms=generation_time_ms,
        )

        if self.allow_early_exit and "<done_thinking/>" in thinking_text:
            result.thinking_early_exit = True
            result.tokens_saved = max(0, thinking_budget - thinking_tokens_used)
            result.thinking_budget_used = thinking_tokens_used
            result.exit_reason = "early_exit_signaled"
            return result

        if (
            self.allow_budget_extension
            and thinking_tokens_used >= thinking_budget
            and thinking_tokens_used < self.max_total_budget
        ):
            extension = min(
                int(thinking_tokens_used * self.extension_ratio),
                self.max_total_budget - thinking_tokens_used,
            )
            if extension > 0:
                result.budget_extended = True
                result.extension_amount = extension
                result.thinking_budget_used = thinking_tokens_used + extension
                result.tokens_saved = max(0, thinking_budget - thinking_tokens_used)
                result.exit_reason = "budget_extended"
            else:
                result.exit_reason = "extension_limit_reached"

        return result

    def control_count(self) -> int:
        return self._control_count


def detect_early_exit(thinking_text: str) -> bool:
    return "<done_thinking/>" in thinking_text


def compute_budget_extension(
    budget_used: int,
    budget_requested: int,
    max_total: int = 512,
    extension_ratio: float = 0.5,
) -> int:
    if budget_used < budget_requested:
        return 0
    if budget_used >= max_total:
        return 0
    extension = int(budget_used * extension_ratio)
    return min(extension, max_total - budget_used)


def adapt_thinking_length(
    thinking_text: str,
    budget_requested: int,
    budget_used: int,
    allow_early_exit: bool = True,
    allow_budget_extension: bool = True,
) -> ThinkingLengthResult:
    controller = DynamicThinkingController(
        allow_early_exit=allow_early_exit,
        allow_budget_extension=allow_budget_extension,
    )
    return controller.control_thinking_length(
        thinking_text, budget_requested, budget_used,
    )
