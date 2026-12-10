"""
Generation 20 — Think-to-answer pipeline.

Thinking directly informs answer generation through a structured bridge.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from ultron_core.lm import UltronLM

__all__ = [
    "ThinkingBridge",
    "BridgeResult",
    "ThinkToAnswerPipeline",
    "extract_thinking_summary",
    "check_answer_consistency",
    "condition_answer_on_thinking",
    "run_think_to_answer_pipeline",
]


@dataclass
class ThinkingBridge:
    thinking_summary: str
    bridge_used: bool
    summary_extraction_time_ms: float
    answer_conditioned: bool
    consistency_checked: bool
    consistency_passed: bool


@dataclass
class BridgeResult:
    answer: str
    thinking_summary: str
    bridge_used: bool
    answer_consistent_with_thinking: bool
    bridge_time_ms: float


class ThinkToAnswerPipeline:
    def __init__(
        self,
        model: UltronLM,
        summary_sentences: int = 3,
        cache_summaries: bool = True,
    ) -> None:
        self.model = model
        self.summary_sentences = summary_sentences
        self.cache_summaries = cache_summaries
        self._summary_cache: dict[str, str] = {}
        self._pipeline_count = 0

    def run(
        self,
        prompt_ids: list[int],
        thinking_tokens: list[int],
        thinking_text: str,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
        use_bridge: bool = True,
    ) -> BridgeResult:
        self._pipeline_count += 1
        start = time.perf_counter()

        summary_start = time.perf_counter()
        if use_bridge and thinking_text.strip():
            thinking_summary = extract_thinking_summary(thinking_text)
            bridge_used = bool(thinking_summary.strip())
        else:
            thinking_summary = ""
            bridge_used = False
        summary_elapsed = (time.perf_counter() - summary_start) * 1000.0

        answer_prompt = list(prompt_ids) + list(thinking_tokens)
        answer_conditioned = False

        if bridge_used:
            summary_ids = [ord(c) % self.model.config.vocab_size for c in thinking_summary]
            if len(answer_prompt) + len(summary_ids) + max_new_tokens <= self.model.config.context:
                answer_prompt = answer_prompt + summary_ids
                answer_conditioned = True

        answer_tokens = self.model.generate(
            answer_prompt, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        )
        answer_text = " ".join(str(t) for t in answer_tokens)

        consistency_passed = check_answer_consistency(answer_text, thinking_summary)

        elapsed = (time.perf_counter() - start) * 1000.0
        return BridgeResult(
            answer=answer_text,
            thinking_summary=thinking_summary,
            bridge_used=bridge_used,
            answer_consistent_with_thinking=consistency_passed,
            bridge_time_ms=elapsed,
        )

    def pipeline_count(self) -> int:
        return self._pipeline_count

    def clear_cache(self) -> None:
        self._summary_cache.clear()


def extract_thinking_summary(thinking_text: str) -> str:
    m = re.search(
        r"<thinking_summary>(.*?)</thinking_summary>",
        thinking_text,
        re.DOTALL,
    )
    if m:
        return m.group(1).strip()
    sentences = [s for s in thinking_text.split(". ") if s.strip()]
    if sentences:
        return ". ".join(sentences[-3:])
    return ""


def check_answer_consistency(answer: str, summary: str) -> bool:
    if not summary.strip():
        return True
    summary_numbers = re.findall(r"\b\d+\b", summary)
    if not summary_numbers:
        return True
    answer_numbers = re.findall(r"\b\d+\b", answer)
    return all(n in answer_numbers for n in summary_numbers)


def condition_answer_on_thinking(
    answer_prompt: list[int],
    thinking_summary: str,
    max_new_tokens: int,
    context: int,
    vocab_size: int = 64,
) -> list[int]:
    if not thinking_summary.strip():
        return answer_prompt
    summary_ids = [ord(c) % vocab_size for c in thinking_summary]
    if len(answer_prompt) + len(summary_ids) + max_new_tokens <= context:
        return answer_prompt + summary_ids
    return answer_prompt


def run_think_to_answer_pipeline(
    model: UltronLM,
    prompt_ids: list[int],
    thinking_tokens: list[int],
    thinking_text: str,
    max_new_tokens: int = 64,
    use_bridge: bool = True,
) -> BridgeResult:
    pipeline = ThinkToAnswerPipeline(model)
    return pipeline.run(
        prompt_ids, thinking_tokens, thinking_text,
        max_new_tokens=max_new_tokens, use_bridge=use_bridge,
    )
