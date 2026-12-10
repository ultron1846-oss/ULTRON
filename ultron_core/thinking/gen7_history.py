"""
Generation 7 — Conversation history in thinking.

Previous turns are included in the thinking context so the model can reference
earlier reasoning and maintain consistency across turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "ConversationTurn",
    "HistoryContext",
    "HistoryManager",
    "build_history_context",
    "fit_context_to_window",
    "check_cross_turn_consistency",
]


@dataclass
class ConversationTurn:
    role: str
    content: str
    thinking: Optional[str] = None
    answer: Optional[str] = None
    turn_index: int = 0
    token_count: int = 0
    timestamp: str = ""

    def to_text(self, include_thinking: bool = True) -> str:
        parts = [f"<|{self.role}|>{self.content}<|endoftext|>"]
        if include_thinking and self.thinking:
            parts.append(f"<thinking>{self.thinking}</thinking>")
        if self.answer:
            parts.append(f"<answer>{self.answer}</answer>")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "thinking": self.thinking,
            "answer": self.answer,
            "turn_index": self.turn_index,
            "token_count": self.token_count,
            "timestamp": self.timestamp,
        }


@dataclass
class HistoryContext:
    turns: list[ConversationTurn] = field(default_factory=list)
    history_text: str = ""
    history_tokens: int = 0
    turns_retained: int = 0
    turns_evicted: int = 0
    context_window: int = 0
    tokens_available: int = 0
    pruning_applied: bool = False


@dataclass
class ConsistencyCheck:
    consistent: bool
    contradictions: list[str]
    referenced_turns: list[int]
    confidence: float


class HistoryManager:
    def __init__(
        self,
        context_window: int = 512,
        reserve_for_generation: int = 64,
        fifo_eviction: bool = True,
        prune_irrelevant: bool = True,
    ) -> None:
        self.context_window = context_window
        self.reserve_for_generation = reserve_for_generation
        self.fifo_eviction = fifo_eviction
        self.prune_irrelevant = prune_irrelevant
        self._turns: list[ConversationTurn] = []
        self._turn_counter = 0

    def add_turn(
        self,
        role: str,
        content: str,
        thinking: Optional[str] = None,
        answer: Optional[str] = None,
    ) -> ConversationTurn:
        turn = ConversationTurn(
            role=role, content=content, thinking=thinking, answer=answer,
            turn_index=self._turn_counter,
        )
        turn.token_count = len(turn.to_text().split())
        self._turns.append(turn)
        self._turn_counter += 1
        return turn

    def get_turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()
        self._turn_counter = 0

    def turn_count(self) -> int:
        return len(self._turns)

    def build_context(self, current_prompt: str, vocab_size: int = 64) -> HistoryContext:
        context = HistoryContext(context_window=self.context_window)
        turns = list(self._turns)

        parts: list[str] = []
        total_tokens = 0
        retained = 0

        for turn in reversed(turns):
            turn_text = turn.to_text()
            turn_tokens = len(turn_text.split())
            if total_tokens + turn_tokens + len(current_prompt.split()) + self.reserve_for_generation > self.context_window:
                break
            parts.insert(0, turn_text)
            total_tokens += turn_tokens
            retained += 1

        context.turns = list(reversed(turns[:retained]))
        context.turns_retained = retained
        context.turns_evicted = len(turns) - retained
        context.history_tokens = total_tokens
        context.tokens_available = self.context_window - total_tokens - self.reserve_for_generation
        current_marker = f"<|user|>{current_prompt}<|endoftext|>\n<|assistant|>"
        context.history_text = "\n".join(parts) + "\n" + current_marker if parts else current_marker
        return context

    def consistency_check(self, current_answer: str, current_thinking: str = "") -> ConsistencyCheck:
        import re
        contradictions: list[str] = []
        referenced: list[int] = []
        current_numbers = set(re.findall(r"\b\d+\b", current_answer))
        for turn in self._turns:
            if turn.answer:
                turn_numbers = set(re.findall(r"\b\d+\b", turn.answer))
                conflicting = current_numbers & turn_numbers
                if conflicting and current_answer != turn.answer:
                    contradictions.append(
                        f"turn {turn.turn_index}: previous answer '{turn.answer}' differs from current '{current_answer}'"
                    )
                    referenced.append(turn.turn_index)
        consistent = len(contradictions) == 0
        confidence = 1.0 if consistent else max(0.0, 1.0 - len(contradictions) * 0.3)
        return ConsistencyCheck(consistent=consistent, contradictions=contradictions, referenced_turns=referenced, confidence=confidence)


def build_history_context(
    history: Optional[list[dict[str, Any]]],
    current_prompt: str,
    context_window: int = 512,
) -> HistoryContext:
    manager = HistoryManager(context_window=context_window)
    if history:
        for index, turn_dict in enumerate(history):
            manager.add_turn(
                role=turn_dict.get("role", "user"),
                content=turn_dict.get("content", ""),
                thinking=turn_dict.get("thinking"),
                answer=turn_dict.get("answer"),
            )
            manager._turns[-1].turn_index = index
    return manager.build_context(current_prompt)


def fit_context_to_window(text: str, max_tokens: int, reserve: int = 64) -> str:
    words = text.split()
    available = max_tokens - reserve
    if len(words) <= available:
        return text
    return " ".join(words[-available:])


def check_cross_turn_consistency(
    current_answer: str,
    history: list[dict[str, Any]],
) -> ConsistencyCheck:
    manager = HistoryManager()
    for turn_dict in history:
        manager.add_turn(
            role=turn_dict.get("role", "user"),
            content=turn_dict.get("content", ""),
            thinking=turn_dict.get("thinking"),
            answer=turn_dict.get("answer"),
        )
    return manager.consistency_check(current_answer)
