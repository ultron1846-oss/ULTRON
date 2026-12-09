"""
Generation 6 — Tool use within thinking.

Tools are called during thinking; results are fed back into subsequent thinking.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "ToolCall",
    "ToolResult",
    "ArithmeticTool",
    "CitationVerificationTool",
    "ToolRegistry",
    "ThinkingToolExecutor",
    "execute_tool_call",
    "parse_tool_call",
    "render_tool_result",
    "default_tool_registry",
]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    step: int = 0
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": dict(self.args), "step": self.step, "raw_text": self.raw_text}

    def call_key(self) -> str:
        return f"{self.name}:{json.dumps(self.args, sort_keys=True)}"


@dataclass
class ToolResult:
    name: str
    result: Optional[str]
    error: Optional[str]
    step: int = 0
    execution_time_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "result": self.result,
            "error": self.error,
            "step": self.step,
            "success": self.success,
            "execution_time_ms": self.execution_time_ms,
        }

    def render(self) -> str:
        if self.error:
            return f'<tool_result name="{self.name}" error="true">{self.error}</tool_result>'
        return f'<tool_result name="{self.name}">{self.result}</tool_result>'


@dataclass
class ToolChain:
    calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    chain_length: int = 0
    loop_detected: bool = False
    fallback_triggered: bool = False

    def add(self, call: ToolCall, result: ToolResult) -> None:
        self.calls.append(call)
        self.results.append(result)
        self.chain_length += 1

    def last_result(self) -> Optional[ToolResult]:
        return self.results[-1] if self.results else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": [c.to_dict() for c in self.calls],
            "results": [r.to_dict() for r in self.results],
            "chain_length": self.chain_length,
            "loop_detected": self.loop_detected,
            "fallback_triggered": self.fallback_triggered,
        }


class ArithmeticTool:
    NAME = "arithmetic"

    def __init__(self) -> None:
        self._call_count = 0

    def execute(self, expression: str) -> str:
        self._call_count += 1
        if not expression or not isinstance(expression, str):
            return "ERROR: empty expression"
        if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
            return "ERROR: invalid expression"
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))
        except ZeroDivisionError:
            return "ERROR: division by zero"
        except SyntaxError:
            return "ERROR: syntax error in expression"
        except Exception as exc:
            return f"ERROR: {exc}"

    def call_count(self) -> int:
        return self._call_count


class CitationVerificationTool:
    NAME = "verify_citation"

    def __init__(self) -> None:
        self._call_count = 0

    def execute(self, claim: str, source: str = "") -> str:
        self._call_count += 1
        if not claim:
            return "ERROR: empty claim"
        from ultron_core.answer_checking import expected_answer, check_expression
        expected = expected_answer(source or "")
        if expected and check_expression(source or "", claim or ""):
            return "VERIFIED"
        return "UNVERIFIED"

    def call_count(self) -> int:
        return self._call_count


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Any] = {}
        self._execution_log: list = []

    def register(self, name: str, tool: Any) -> None:
        if not hasattr(tool, "execute"):
            raise LMError(f"tool {name!r} must have an execute() method")
        self._tools[name] = tool

    def get(self, name: str) -> Optional[Any]:
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return name in self._tools

    def execute(self, name: str, **kwargs: Any) -> ToolResult:
        start = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            result = ToolResult(name=name, result=None, error=f"unknown tool: {name}", step=0)
        else:
            try:
                result_text = tool.execute(**kwargs)
                result = ToolResult(
                    name=name, result=result_text, error=None, step=0,
                    execution_time_ms=(time.perf_counter() - start) * 1000.0,
                )
            except Exception as exc:
                result = ToolResult(
                    name=name, result=None, error=f"execution error: {exc}", step=0,
                    execution_time_ms=(time.perf_counter() - start) * 1000.0,
                )
        self._execution_log.append((name, dict(kwargs), result))
        return result

    def default_registry(self) -> None:
        self.register("arithmetic", ArithmeticTool())
        self.register("verify_citation", CitationVerificationTool())

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


class ThinkingToolExecutor:
    def __init__(
        self,
        model: UltronLM,
        registry: Optional[ToolRegistry] = None,
        max_tool_calls: int = 5,
        max_chain_steps: int = 10,
        batch_independent: bool = True,
    ) -> None:
        self.model = model
        self.registry = registry or ToolRegistry()
        self.registry.default_registry()
        self.max_tool_calls = max_tool_calls
        self.max_chain_steps = max_chain_steps
        self.batch_independent = batch_independent
        self._executions = 0

    def execute_thinking_with_tools(
        self,
        prompt_ids: list[int],
        thinking_budget: int = 32,
        answer_budget: int = 64,
        vocab: int = 64,
    ):
        self._executions += 1
        phase_markers = {
            "decomposition": vocab - 4,
            "hypotheses": vocab - 3,
            "red_team": vocab - 2,
            "synthesis": vocab - 1,
        }
        thinking_tokens: list[int] = []
        chain = ToolChain()
        seen_calls: set = set()
        tool_calls_made = 0

        decomp_budget = max(1, thinking_budget // 4)
        decomp_prompt = prompt_ids + [phase_markers["decomposition"]]
        decomp_tokens = self.model.generate(decomp_prompt, max_new_tokens=decomp_budget)
        thinking_tokens.extend(decomp_tokens)

        decomp_text = " ".join(str(t) for t in decomp_tokens)
        tool_call = parse_tool_call(decomp_text)
        if tool_call is not None and tool_calls_made < self.max_tool_calls:
            result = self._execute_single_tool(tool_call, chain, seen_calls)
            chain.fallback_triggered = result["fallback"]
            tool_calls_made += 1
            result_text = result["rendered"]
            result_ids = [ord(c) % vocab for c in result_text]
            thinking_tokens.extend(result_ids[: max(0, thinking_budget - len(thinking_tokens))])

        for phase_name in ("hypotheses", "red_team", "synthesis"):
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break
            phase_budget = min(decomp_budget, remaining)
            phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]
            phase_tokens = self.model.generate(phase_prompt, max_new_tokens=phase_budget)
            thinking_tokens.extend(phase_tokens)

            phase_text = " ".join(str(t) for t in phase_tokens)
            tool_call = parse_tool_call(phase_text)
            if tool_call is not None and tool_calls_made < self.max_tool_calls:
                result = self._execute_single_tool(tool_call, chain, seen_calls)
                chain.fallback_triggered = result["fallback"]
                tool_calls_made += 1
                result_text = result["rendered"]
                result_ids = [ord(c) % vocab for c in result_text]
                thinking_tokens.extend(result_ids[: max(0, thinking_budget - len(thinking_tokens))])

        answer_prompt = prompt_ids + thinking_tokens
        answer_tokens = self.model.generate(answer_prompt, max_new_tokens=answer_budget)
        return thinking_tokens, chain, answer_tokens

    def _execute_single_tool(self, tool_call, chain, seen_calls):
        call_key = tool_call.call_key()
        fallback = False
        if call_key in seen_calls:
            chain.loop_detected = True
            rendered = f'<tool_result name="{tool_call.name}" error="true">loop detected</tool_result>'
            chain.add(tool_call, ToolResult(name=tool_call.name, result=None, error="loop detected", step=chain.chain_length))
            return {"fallback": fallback, "rendered": rendered}
        seen_calls.add(call_key)
        if chain.chain_length >= self.max_chain_steps:
            fallback = True
            chain.fallback_triggered = True
            rendered = f'<tool_result name="{tool_call.name}" error="true">chain limit reached</tool_result>'
            chain.add(tool_call, ToolResult(name=tool_call.name, result=None, error="chain limit reached", step=chain.chain_length))
            return {"fallback": fallback, "rendered": rendered}
        result = self.registry.execute(tool_call.name, **tool_call.args)
        result.step = chain.chain_length
        tool_call.step = chain.chain_length
        chain.add(tool_call, result)
        return {"fallback": fallback, "rendered": result.render()}

    def executions(self) -> int:
        return self._executions


TOOL_CALL_PATTERN = re.compile(r'<tool_call\s+name="([^"]+)"\s+args="(\{.*?\})"/>')


def parse_tool_call(text: str) -> Optional[ToolCall]:
    m = TOOL_CALL_PATTERN.search(text)
    if not m:
        return None
    try:
        args = json.loads(m.group(2))
    except Exception:
        args = {}
    return ToolCall(name=m.group(1), args=args, raw_text=m.group(0))


def execute_tool_call(name: str, registry: ToolRegistry, **kwargs: Any) -> ToolResult:
    return registry.execute(name, **kwargs)


def render_tool_result(result: ToolResult) -> str:
    return result.render()


def default_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.default_registry()
    return registry
