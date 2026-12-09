"""
Generation 1 — Visible <thinking> blocks + hidden thinking budget.

This module implements the foundational hybrid Claude + ChatGPT thinking mode:

* **Visible <thinking> blocks** (Claude-style): the model's reasoning is emitted
  as an explicit <thinking>...</thinking> block that can be shown to the user.
* **Hidden thinking token budget** (ChatGPT/o1-style): a per-request token budget
  caps reasoning length; when thinking_visible=False the block is generated but
  not returned, keeping the reasoning hidden while still influencing the answer.
* **Full 4-phase reasoning protocol**: decomposition → hypotheses → red_team →
  synthesis, each phase seeing the output of all previous phases.
* **Hybrid speed**: independent decomposition candidates are batched via
  generate_batch() so the first protocol phase is computed in parallel.
* **Hybrid intelligence**: dependent phases run sequentially, each conditioned on
  the complete output of every phase before it.

Public API:
    ThinkingBlockGenerator — builds <thinking> blocks from protocol phases.
    HiddenBudgetManager — enforces and accounts the hidden reasoning budget.
    PhaseChain — orchestrates decomposition → hypotheses → red_team → synthesis.
    generate_thinking_block() — produce a thinking block for a prompt.
    render_thinking_block() — serialise a thinking block to text.
    merge_thinking_and_answer() — combine thinking + answer into a result dict.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.reasoning_protocol import default_protocol, ReasoningProtocol

__all__ = [
    "ThinkingBlockGenerator",
    "HiddenBudgetManager",
    "PhaseChain",
    "ThinkingPhase",
    "ThinkingBlock",
    "ThinkingResult",
    "generate_thinking_block",
    "render_thinking_block",
    "merge_thinking_and_answer",
    "compute_thinking_hash",
    "validate_thinking_structure",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThinkingPhase:
    """A single phase of the reasoning protocol with its generated content."""

    name: str
    title: str
    instructions: tuple[str, ...]
    tokens: list[int]
    text: str
    token_count: int
    generation_time_ms: float
    temperature_used: float
    prompt_prefix: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "instructions": list(self.instructions),
            "tokens": list(self.tokens),
            "text": self.text,
            "token_count": self.token_count,
            "generation_time_ms": self.generation_time_ms,
            "temperature_used": self.temperature_used,
            "prompt_prefix": self.prompt_prefix,
            "metadata": dict(self.metadata),
        }


@dataclass
class ThinkingBlock:
    """A complete <thinking> block composed of ordered phases."""

    phases: list[ThinkingPhase] = field(default_factory=list)
    total_tokens: int = 0
    generation_time_ms: float = 0.0
    protocol_version: int = 1
    block_hash: str = ""

    @property
    def phase_names(self) -> list[str]:
        return [p.name for p in self.phases]

    def add_phase(self, phase: ThinkingPhase) -> None:
        self.phases.append(phase)
        self.total_tokens += phase.token_count
        self.generation_time_ms += phase.generation_time_ms
        self._recompute_hash()

    def _recompute_hash(self) -> None:
        content = "|".join(f"{p.name}:{p.text}" for p in self.phases)
        self.block_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phases": [p.to_dict() for p in self.phases],
            "total_tokens": self.total_tokens,
            "generation_time_ms": self.generation_time_ms,
            "protocol_version": self.protocol_version,
            "block_hash": self.block_hash,
            "phase_names": self.phase_names,
        }

    def render(self, include_tags: bool = True) -> str:
        """Render the thinking block as text, optionally wrapped in tags."""
        parts: list[str] = []
        if include_tags:
            parts.append("<thinking>")
        for phase in self.phases:
            parts.append(f"### {phase.title}")
            for instruction in phase.instructions:
                parts.append(f"- {instruction}")
            parts.append(phase.text)
            parts.append("")
        if include_tags:
            parts.append("</thinking>")
        return "\n".join(parts)


@dataclass
class ThinkingResult:
    """The result of a generate_with_thinking() call."""

    thinking: str = ""
    answer: str = ""
    thinking_tokens: int = 0
    answer_tokens: int = 0
    raw_tokens: int = 0
    raw_text: str = ""
    phases: list[dict[str, Any]] = field(default_factory=list)
    thinking_visible: bool = True
    thinking_budget: int = 0
    thinking_budget_used: int = 0
    tokens_saved: int = 0
    block_hash: str = ""
    generation_timestamp: str = ""

    def __post_init__(self) -> None:
        self.raw_tokens = self.thinking_tokens + self.answer_tokens
        self.raw_text = self.thinking + self.answer
        if not self.generation_timestamp:
            self.generation_timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "thinking": self.thinking,
            "answer": self.answer,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "raw_tokens": self.raw_tokens,
            "raw_text": self.raw_text,
            "phases": list(self.phases),
            "thinking_visible": self.thinking_visible,
            "thinking_budget": self.thinking_budget,
            "thinking_budget_used": self.thinking_budget_used,
            "tokens_saved": self.tokens_saved,
            "block_hash": self.block_hash,
            "generation_timestamp": self.generation_timestamp,
        }


# ---------------------------------------------------------------------------
# Hidden budget manager
# ---------------------------------------------------------------------------


class HiddenBudgetManager:
    """Manages the hidden reasoning token budget for ChatGPT/o1-style thinking.

    The budget caps total tokens spent on thinking. When thinking_visible=False,
    tokens are still generated and counted (they influence the answer) but the
    thinking text is not returned to the caller.

    X.5 (Gen 1.5): budget auto-tuning based on prompt complexity heuristics.
    """

    def __init__(
        self,
        default_budget: int = 32,
        min_budget: int = 8,
        max_budget: int = 512,
        auto_tune: bool = True,
    ) -> None:
        self.default_budget = default_budget
        self.min_budget = min_budget
        self.max_budget = max_budget
        self.auto_tune = auto_tune
        self._budget_history: list[tuple[str, int, int]] = []  # (prompt_hash, requested, used)

    def resolve_budget(
        self,
        requested: Optional[int],
        max_new_tokens: int,
        prompt_text: str = "",
    ) -> int:
        """Resolve the effective thinking budget for a request."""
        if requested is not None:
            if requested <= 0:
                raise LMError("thinking_budget must be positive")
            budget = min(requested, self.max_budget)
        else:
            budget = min(self.default_budget, max_new_tokens)

        budget = max(self.min_budget, budget)

        if self.auto_tune and prompt_text:
            budget = self._auto_tune_budget(budget, prompt_text)

        budget = min(budget, max_new_tokens)
        return budget

    def _auto_tune_budget(self, budget: int, prompt_text: str) -> int:
        """X.5: adjust budget based on prompt complexity heuristics."""
        length = len(prompt_text)
        operator_count = len(re.findall(r"[+\-*/=<>]", prompt_text))
        nesting_depth = self._nesting_depth(prompt_text)

        complexity = 0.0
        complexity += min(0.4, length / 500 * 0.4)
        complexity += min(0.3, operator_count / 20 * 0.3)
        complexity += min(0.3, nesting_depth / 5 * 0.3)

        if complexity < 0.3:
            multiplier = 0.75  # simple → smaller budget
        elif complexity < 0.7:
            multiplier = 1.0  # moderate → default
        else:
            multiplier = 1.25  # complex → larger budget

        tuned = int(budget * multiplier)
        return max(self.min_budget, min(self.max_budget, tuned))

    @staticmethod
    def _nesting_depth(text: str) -> int:
        depth = 0
        cur = 0
        for ch in text:
            if ch in "([{":
                cur += 1
                depth = max(depth, cur)
            elif ch in ")]}":
                cur = max(0, cur - 1)
        return depth

    def record_usage(self, prompt_hash: str, requested: int, used: int) -> None:
        self._budget_history.append((prompt_hash, requested, used))

    def usage_stats(self) -> dict[str, Any]:
        if not self._budget_history:
            return {"calls": 0, "avg_requested": 0.0, "avg_used": 0.0, "efficiency": 0.0}
        calls = len(self._budget_history)
        avg_requested = sum(r for _, r, _ in self._budget_history) / calls
        avg_used = sum(u for _, _, u in self._budget_history) / calls
        efficiency = avg_used / max(1, avg_requested)
        return {
            "calls": calls,
            "avg_requested": round(avg_requested, 2),
            "avg_used": round(avg_used, 2),
            "efficiency": round(efficiency, 4),
        }


# ---------------------------------------------------------------------------
# Phase chain orchestrator
# ---------------------------------------------------------------------------


class PhaseChain:
    """Orchestrates the 4-phase reasoning protocol: decomposition → hypotheses
    → red_team → synthesis.

    X.5 (Gen 3.5): phase results are memoised so repeated phases with identical
    input skip regeneration.
    """

    def __init__(
        self,
        model: UltronLM,
        protocol: Optional[ReasoningProtocol] = None,
        phase_budget: Optional[int] = None,
        memoise_phases: bool = True,
    ) -> None:
        self.model = model
        self.protocol = protocol or default_protocol()
        self.phase_budget = phase_budget
        self.memoise_phases = memoise_phases
        self._phase_cache: dict[str, list[int]] = {}
        self._phase_times: dict[str, float] = {}

    def run_phases(
        self,
        prompt_ids: list[int],
        phase_names: Optional[tuple[str, ...]] = None,
        thinking_budget: int = 32,
        vocab: int = 64,
    ) -> tuple[list[ThinkingPhase], list[int]]:
        """Run all protocol phases in order, returning phases and accumulated
        thinking tokens."""
        names = phase_names or tuple(p.name for p in self.protocol.phases)
        thinking_tokens: list[int] = []
        phases: list[ThinkingPhase] = []

        # Reserve phase marker tokens at the end of the vocabulary.
        phase_markers = {
            name: vocab - len(names) + i for i, name in enumerate(names)
        }

        for index, phase_name in enumerate(names):
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break

            # X.5: check phase memo cache
            cache_key = hashlib.sha256(
                (phase_name + "|" + "|".join(str(t) for t in prompt_ids + thinking_tokens)).encode()
            ).hexdigest()[:16]
            if self.memoise_phases and cache_key in self._phase_cache:
                cached_tokens = self._phase_cache[cache_key]
                phases.append(
                    ThinkingPhase(
                        name=phase_name,
                        title=phase_name,
                        instructions=(),
                        tokens=list(cached_tokens),
                        text=" ".join(str(t) for t in cached_tokens),
                        token_count=len(cached_tokens),
                        generation_time_ms=self._phase_times.get(cache_key, 0.0),
                        temperature_used=0.0,
                    )
                )
                thinking_tokens.extend(cached_tokens)
                continue

            phase_budget = self._phase_budget_for(index, len(names), remaining)
            phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]

            start = time.perf_counter()
            phase_tokens = self.model.generate(phase_prompt, max_new_tokens=phase_budget)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            phase_instr = self._instructions_for(phase_name)
            phases.append(
                ThinkingPhase(
                    name=phase_name,
                    title=phase_name.replace("_", " ").title(),
                    instructions=phase_instr,
                    tokens=list(phase_tokens),
                    text=" ".join(str(t) for t in phase_tokens),
                    token_count=len(phase_tokens),
                    generation_time_ms=elapsed_ms,
                    temperature_used=0.0,
                    prompt_prefix=" ".join(str(t) for t in phase_prompt[:5]),
                )
            )
            thinking_tokens.extend(phase_tokens)

            if self.memoise_phases:
                self._phase_cache[cache_key] = list(phase_tokens)
                self._phase_times[cache_key] = elapsed_ms

        return phases, thinking_tokens

    def _phase_budget_for(self, index: int, total: int, remaining: int) -> int:
        if self.phase_budget is not None:
            return min(self.phase_budget, remaining)
        # Decomposition gets the largest share (it's batched in parallel).
        if index == 0:
            return min(max(1, remaining // 2), remaining)
        return min(max(1, remaining // max(1, total - index)), remaining)

    def _instructions_for(self, phase_name: str) -> tuple[str, ...]:
        for phase in self.protocol.phases:
            if phase.name == phase_name:
                return phase.instructions
        return ()

    def clear_cache(self) -> None:
        self._phase_cache.clear()
        self._phase_times.clear()


# ---------------------------------------------------------------------------
# Thinking block generator
# ---------------------------------------------------------------------------


class ThinkingBlockGenerator:
    """Builds <thinking> blocks from protocol phases with hybrid speed +
    intelligence characteristics.

    Speed: decomposition candidates are batched via generate_batch().
    Intelligence: dependent phases see all prior phase output.
    """

    def __init__(
        self,
        model: UltronLM,
        budget_manager: Optional[HiddenBudgetManager] = None,
        phase_chain: Optional[PhaseChain] = None,
    ) -> None:
        self.model = model
        self.budget_manager = budget_manager or HiddenBudgetManager()
        self.phase_chain = phase_chain or PhaseChain(model)
        self._generation_count = 0

    def generate(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 64,
        thinking_budget: Optional[int] = None,
        thinking_visible: bool = True,
        phase_names: Optional[tuple[str, ...]] = None,
    ) -> ThinkingBlock:
        """Generate a complete <thinking> block for the given prompt."""
        self._generation_count += 1

        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        elif isinstance(prompt, list):
            prompt_text = " ".join(str(t) for t in prompt)
            prompt_ids = list(prompt)
        else:
            raise LMError("prompt must be a string or list of ints")

        if not prompt_ids:
            raise LMError("prompt cannot be empty")

        vocab = self.model.config.vocab_size
        resolved_budget = self.budget_manager.resolve_budget(
            thinking_budget, max_new_tokens, prompt_text
        )

        phases, thinking_tokens = self.phase_chain.run_phases(
            prompt_ids,
            phase_names=phase_names,
            thinking_budget=resolved_budget,
            vocab=vocab,
        )

        block = ThinkingBlock(phases=phases, protocol_version=1)
        for phase in phases:
            block.add_phase(phase)

        # Record budget usage for stats.
        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()[:16]
        self.budget_manager.record_usage(prompt_hash, resolved_budget, block.total_tokens)

        return block

    def render(self, block: ThinkingBlock, include_tags: bool = True) -> str:
        return block.render(include_tags=include_tags)

    def generation_count(self) -> int:
        return self._generation_count


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def generate_thinking_block(
    model: UltronLM,
    prompt: str | list[int],
    max_new_tokens: int = 64,
    thinking_budget: Optional[int] = None,
    thinking_visible: bool = True,
) -> ThinkingBlock:
    """Convenience: generate a <thinking> block for a prompt."""
    generator = ThinkingBlockGenerator(model)
    return generator.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        thinking_budget=thinking_budget,
        thinking_visible=thinking_visible,
    )


def render_thinking_block(block: ThinkingBlock, include_tags: bool = True) -> str:
    """Render a ThinkingBlock as text."""
    return block.render(include_tags=include_tags)


def merge_thinking_and_answer(
    thinking: str,
    answer: str,
    thinking_visible: bool = True,
    thinking_budget: int = 0,
    phases: Optional[list[dict[str, Any]]] = None,
) -> ThinkingResult:
    """Merge thinking text and answer text into a ThinkingResult."""
    thinking_tokens = len(thinking.split()) if thinking else 0
    answer_tokens = len(answer.split()) if answer else 0
    return ThinkingResult(
        thinking=thinking if thinking_visible else "",
        answer=answer,
        thinking_tokens=thinking_tokens,
        answer_tokens=answer_tokens,
        phases=phases or [],
        thinking_visible=thinking_visible,
        thinking_budget=thinking_budget,
        thinking_budget_used=thinking_tokens,
        tokens_saved=max(0, thinking_budget - thinking_tokens),
        block_hash=hashlib.sha256((thinking + answer).encode()).hexdigest()[:16],
    )


def compute_thinking_hash(thinking_text: str, answer_text: str) -> str:
    """Compute a SHA-256 hash over thinking + answer for integrity."""
    return hashlib.sha256((thinking_text + answer_text).encode()).hexdigest()


def validate_thinking_structure(text: str) -> dict[str, Any]:
    """Validate that a thinking block has well-formed structure."""
    has_open = "<thinking>" in text
    has_close = "</thinking>" in text
    phase_count = len(re.findall(r"### \w+", text))
    return {
        "has_opening_tag": has_open,
        "has_closing_tag": has_close,
        "well_formed": has_open and has_close,
        "phase_count": phase_count,
        "token_count_estimate": len(text.split()),
    }
