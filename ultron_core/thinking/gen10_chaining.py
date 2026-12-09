"""
Generation 10 — Multi-step tool chaining.

Chained tool calls in thinking: output of one tool feeds the input of the next.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "ChainStep",
    "ToolChain",
    "ChainExecutor",
    "ChainResult",
    "execute_chain",
    "detect_loop",
    "fallback_to_reasoning",
]


@dataclass
class ChainStep:
    step_index: int
    tool_name: str
    args: dict[str, Any]
    result: Optional[str]
    error: Optional[str]
    execution_time_ms: float
    input_from_previous: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "tool_name": self.tool_name,
            "args": dict(self.args),
            "result": self.result,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
            "input_from_previous": self.input_from_previous,
        }

    @property
    def success(self) -> bool:
        return self.error is None


@dataclass
class ToolChain:
    steps: list[ChainStep] = field(default_factory=list)
    chain_length: int = 0
    loop_detected: bool = False
    fallback_triggered: bool = False
    total_execution_time_ms: float = 0.0

    def add_step(self, step: ChainStep) -> None:
        self.steps.append(step)
        self.chain_length += 1
        self.total_execution_time_ms += step.execution_time_ms

    def last_step(self) -> Optional[ChainStep]:
        return self.steps[-1] if self.steps else None

    def step_names(self) -> list[str]:
        return [s.tool_name for s in self.steps]

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "chain_length": self.chain_length,
            "loop_detected": self.loop_detected,
            "fallback_triggered": self.fallback_triggered,
            "total_execution_time_ms": self.total_execution_time_ms,
        }


@dataclass
class ChainResult:
    chain: ToolChain
    thinking_tokens: list[int]
    answer_tokens: list[int]
    final_answer: str
    chain_used: bool
    fallback_reason: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain": self.chain.to_dict(),
            "thinking_tokens": list(self.thinking_tokens),
            "answer_tokens": list(self.answer_tokens),
            "final_answer": self.final_answer,
            "chain_used": self.chain_used,
            "fallback_reason": self.fallback_reason,
        }


class ChainExecutor:
    def __init__(
        self,
        model: UltronLM,
        registry: Any = None,
        max_chain_steps: int = 10,
        max_tool_calls: int = 5,
        vocab: int = 64,
        parallel_independent: bool = True,
    ) -> None:
        self.model = model
        self.registry = registry
        self.max_chain_steps = max_chain_steps
        self.max_tool_calls = max_tool_calls
        self.vocab = vocab
        self.parallel_independent = parallel_independent
        self._chain_count = 0

    def execute_chain(
        self,
        prompt_ids: list[int],
        thinking_budget: int = 32,
        answer_budget: int = 64,
        phase_markers: Optional[dict[str, int]] = None,
    ) -> ChainResult:
        self._chain_count += 1
        start = time.perf_counter()
        markers = phase_markers or {
            "decomposition": self.vocab - 4,
            "hypotheses": self.vocab - 3,
            "red_team": self.vocab - 2,
            "synthesis": self.vocab - 1,
        }
        thinking_tokens: list[int] = []
        chain = ToolChain()
        seen_calls: set = set()
        tool_calls_made = 0
        fallback_reason: Optional[str] = None

        decomp_budget = max(1, thinking_budget // 4)
        decomp_prompt = prompt_ids + [markers["decomposition"]]
        decomp_tokens = self.model.generate(decomp_prompt, max_new_tokens=decomp_budget)
        thinking_tokens.extend(decomp_tokens)

        decomp_text = " ".join(str(t) for t in decomp_tokens)
        tool_call = self._parse_tool_call(decomp_text)
        if tool_call is not None:
            step_result = self._execute_chain_step(tool_call, chain, seen_calls, 0)
            chain.add_step(step_result)
            tool_calls_made += 1
            if not step_result.success:
                fallback_reason = f"tool {tool_call.name} failed: {step_result.error}"
            result_text = f'<tool_result name="{tool_call.name}">{step_result.result or step_result.error}</tool_result>'
            result_ids = [ord(c) % self.vocab for c in result_text]
            thinking_tokens.extend(result_ids[: max(0, thinking_budget - len(thinking_tokens))])

        for phase_name in ("hypotheses", "red_team", "synthesis"):
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break
            if chain.chain_length >= self.max_chain_steps:
                fallback_reason = "max chain steps reached"
                chain.fallback_triggered = True
                break
            phase_budget = min(decomp_budget, remaining)
            phase_prompt = prompt_ids + thinking_tokens + [markers[phase_name]]
            phase_tokens = self.model.generate(phase_prompt, max_new_tokens=phase_budget)
            thinking_tokens.extend(phase_tokens)

            phase_text = " ".join(str(t) for t in phase_tokens)
            tool_call = self._parse_tool_call(phase_text)
            if tool_call is not None and tool_calls_made < self.max_tool_calls:
                step_result = self._execute_chain_step(tool_call, chain, seen_calls, chain.chain_length)
                chain.add_step(step_result)
                tool_calls_made += 1
                if step_result.error and chain.chain_length >= self.max_chain_steps:
                    fallback_reason = "chain limit after error"
                    chain.fallback_triggered = True
                    break
                result_text = f'<tool_result name="{tool_call.name}">{step_result.result or step_result.error}</tool_result>'
                result_ids = [ord(c) % self.vocab for c in result_text]
                thinking_tokens.extend(result_ids[: max(0, thinking_budget - len(thinking_tokens))])

        answer_prompt = prompt_ids + thinking_tokens
        answer_tokens = self.model.generate(answer_prompt, max_new_tokens=answer_budget)
        final_answer = " ".join(str(t) for t in answer_tokens)

        return ChainResult(
            chain=chain,
            thinking_tokens=list(thinking_tokens),
            answer_tokens=list(answer_tokens),
            final_answer=final_answer,
            chain_used=chain.chain_length > 0,
            fallback_reason=fallback_reason,
        )

    def _execute_chain_step(self, tool_call, chain, seen_calls, step_index):
        start = time.perf_counter()
        call_key = tool_call.call_key()
        if call_key in seen_calls:
            chain.loop_detected = True
            elapsed = (time.perf_counter() - start) * 1000.0
            return ChainStep(
                step_index=step_index,
                tool_name=tool_call.name,
                args=dict(tool_call.args),
                result=None,
                error="loop detected: same tool call repeated",
                execution_time_ms=elapsed,
                input_from_previous=chain.chain_length > 0,
            )
        seen_calls.add(call_key)
        if self.registry is None:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ChainStep(
                step_index=step_index,
                tool_name=tool_call.name,
                args=dict(tool_call.args),
                result=None,
                error="no tool registry available",
                execution_time_ms=elapsed,
                input_from_previous=chain.chain_length > 0,
            )
        try:
            result = self.registry.execute(tool_call.name, **tool_call.args)
            elapsed = (time.perf_counter() - start) * 1000.0
            return ChainStep(
                step_index=step_index,
                tool_name=tool_call.name,
                args=dict(tool_call.args),
                result=result.result,
                error=result.error,
                execution_time_ms=elapsed,
                input_from_previous=chain.chain_length > 0,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ChainStep(
                step_index=step_index,
                tool_name=tool_call.name,
                args=dict(tool_call.args),
                result=None,
                error=f"execution error: {exc}",
                execution_time_ms=elapsed,
                input_from_previous=chain.chain_length > 0,
            )

    def _parse_tool_call(self, text: str):
        from .gen6_tool_use import parse_tool_call
        return parse_tool_call(text)

    def chain_count(self) -> int:
        return self._chain_count


def detect_loop(tool_name: str, args: dict[str, Any], history: list[dict[str, Any]]) -> bool:
    call_key = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
    for entry in history:
        entry_key = f"{entry.get('tool_name', '')}:{json.dumps(entry.get('args', {}), sort_keys=True)}"
        if entry_key == call_key:
            return True
    return False


def fallback_to_reasoning(
    model: UltronLM,
    prompt_ids: list[int],
    thinking_tokens: list[int],
    answer_budget: int = 64,
) -> list[int]:
    answer_prompt = prompt_ids + thinking_tokens
    return model.generate(answer_prompt, max_new_tokens=answer_budget)


def execute_chain(
    model: UltronLM,
    prompt_ids: list[int],
    thinking_budget: int = 32,
    answer_budget: int = 64,
    max_chain_steps: int = 10,
    registry: Any = None,
) -> ChainResult:
    executor = ChainExecutor(model=model, registry=registry, max_chain_steps=max_chain_steps)
    return executor.execute_chain(
        prompt_ids, thinking_budget=thinking_budget, answer_budget=answer_budget,
    )
