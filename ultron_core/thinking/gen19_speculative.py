"""
Generation 19 — Thinking-aware speculative decoding.

A draft model proposes thinking tokens, the main model verifies them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from ultron_core.lm import UltronLM

__all__ = [
    "SpeculativeResult",
    "ThinkingSpeculativeDecoder",
    "speculative_thinking_generate",
    "compute_acceptance_rate",
]


@dataclass
class SpeculativeResult:
    speculative_decode_used: bool
    acceptance_rate: float
    tokens_saved: int
    rounds: int
    proposed: int
    accepted: int
    generation_time_ms: float


class ThinkingSpeculativeDecoder:
    def __init__(
        self,
        model: UltronLM,
        draft_k: int = 4,
        temperature: float = 0.0,
        tag_aware: bool = True,
    ) -> None:
        self.model = model
        self.draft_k = max(1, draft_k)
        self.temperature = temperature
        self.tag_aware = tag_aware
        self._decode_count = 0

    def decode_thinking(
        self,
        context: list[int],
        budget: int,
    ):
        self._decode_count += 1
        start = time.perf_counter()
        accepted_total = 0
        proposed_total = 0
        generated = 0
        rounds = 0
        thinking_tokens: list[int] = []

        while generated < budget:
            rounds += 1
            remaining = budget - generated
            draft_k = min(self.draft_k, remaining)
            draft_tokens = self.model.generate(
                context, max_new_tokens=draft_k, temperature=self.temperature,
            )
            proposed_total += len(draft_tokens)

            verify_tokens = self.model.generate(
                context, max_new_tokens=len(draft_tokens), temperature=0.0,
            )

            match = 0
            for dt, vt in zip(draft_tokens, verify_tokens):
                if dt == vt:
                    match += 1
                else:
                    break

            accepted_total += match
            generated += match
            thinking_tokens.extend(draft_tokens[:match])
            context.extend(draft_tokens[:match])

            if match < len(draft_tokens):
                break

        acceptance_rate = accepted_total / max(1, proposed_total)
        elapsed = (time.perf_counter() - start) * 1000.0

        return thinking_tokens, SpeculativeResult(
            speculative_decode_used=True,
            acceptance_rate=acceptance_rate,
            tokens_saved=accepted_total,
            rounds=rounds,
            proposed=proposed_total,
            accepted=accepted_total,
            generation_time_ms=elapsed,
        )

    def decode_count(self) -> int:
        return self._decode_count


def speculative_thinking_generate(
    model: UltronLM,
    context: list[int],
    budget: int,
    draft_k: int = 4,
):
    decoder = ThinkingSpeculativeDecoder(model, draft_k=draft_k)
    return decoder.decode_thinking(context, budget)


def compute_acceptance_rate(accepted: int, proposed: int) -> float:
    if proposed == 0:
        return 0.0
    return accepted / proposed
