"""ReAct agent loop: autonomous reasoning + tool use cycles.

Implements the ReAct (Reason + Act) pattern:

1. **Think** — analyze the question and decide which tool(s) can help
2. **Act** — call one or more agent tools (in parallel when independent)
3. **Observe** — process tool results into observations
4. **Repeat** — feed observations back as context until the answer is found
   or the step budget is exhausted

Unlike a pure neural ReAct loop, this implementation routes to tools using
keyword and pattern matching on the question, so it works without a trained
model.  Tool results are fed back as context for progressive reasoning.

Public API:
    ReActConfig — configuration for the agent loop.
    ReActStep — one think/act/observe cycle (may contain multiple tool calls).
    ReActResult — the final result of the loop.
    ReActAgent — the agent that runs the loop.
    run_react_agent — convenience function.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from .agent_tools import execute_tool, get_tool_specs

__all__ = [
    "ReActConfig",
    "ReActStep",
    "ReActResult",
    "ReActAgent",
    "ReActToolCall",
    "ReActToolResult",
    "run_react_agent",
]


#: Keywords that suggest a tool is relevant, mapped to tool names.
_TOOL_KEYWORDS: dict[str, list[str]] = {
    "science_solve": [
        "kinetic energy", "carnot", "balance", "stoichiometry", "physics",
        "chemistry", "thermodynamics", "mechanics", "quantum", "logic",
        "momentum", "force", "energy", "molar", "reaction",
    ],
    "math_solver": [
        "solve", "equation", "calculate", "arithmetic", "evaluate", "simplify",
        "linear", "variable", "x =", "how much",
    ],
    "knowledge_search": [
        "knowledge bank", "starter knowledge", "concept", "topic", "subject",
        "grade", "university",
    ],
    "web_research": [
        "look up", "fetch", "retrieve", "wikipedia", "pypi", "github", "website",
        "web page", "url",
    ],
    "web_search": [
        "search", "web search", "duckduckgo", "find online", "search the web",
    ],
    "assess_source": [
        "assess", "reliability", "trustworthy", "source score", "credibility",
        "is this source",
    ],
    "code_exec": [
        "python", "code", "execute", "run code", "script", "program", "plot",
        "dataframe", "numpy",
    ],
}


#: Tool names that depend on the output of another tool before they can run.
#: assess_source needs a URL from web_research/web_search first.
_DEPENDENT_TOOL_PAIRS: tuple[tuple[str, str], ...] = (
    ("assess_source", "web_research"),
    ("assess_source", "web_search"),
)


@dataclass
class ReActConfig:
    """Configuration for the ReAct agent loop."""

    max_steps: int = 10
    """Maximum number of think/act/observe cycles."""

    stop_on_answer: bool = True
    """Stop when the agent has enough information to answer."""

    parallel_tool_calls: bool = True
    """Whether to call independent tools in parallel within a step."""


@dataclass
class ReActToolCall:
    """A single tool invocation within a step."""

    tool_name: str
    arguments: dict[str, Any]


@dataclass
class ReActToolResult:
    """The result of a single tool invocation."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    observation: str
    succeeded: bool


@dataclass
class ReActStep:
    """One think/act/observe cycle.

    May contain multiple tool calls executed in parallel when they are
    independent of each other.
    """

    step: int
    thought: str
    tool_calls: list[ReActToolCall] = field(default_factory=list)
    tool_results: list[ReActToolResult] = field(default_factory=list)
    observation: str | None = None
    is_final: bool = False
    duration_seconds: float = 0.0


@dataclass
class ReActResult:
    """The final result of a ReAct agent loop."""

    answer: str
    steps: list[ReActStep]
    total_steps: int
    total_duration_seconds: float
    tools_used: list[str]


class ReActAgent:
    """An autonomous agent that reasons and acts using ULTRON tools."""

    def __init__(self, config: ReActConfig | None = None):
        self.config = config or ReActConfig()
        self._tool_specs = None

    @property
    def tool_specs(self) -> list[dict[str, Any]]:
        if self._tool_specs is None:
            self._tool_specs = get_tool_specs()
        return self._tool_specs

    def _select_tools(self, question: str) -> list[ReActToolCall]:
        """Select all relevant tools for a question using keyword matching.

        Returns a list of tool calls, ranked by relevance score.  Multiple
        tools can be selected when the question touches several domains.
        """
        question_lower = question.lower()
        scored: list[tuple[int, str]] = []

        for tool_name, keywords in _TOOL_KEYWORDS.items():
            # Multi-word keywords are stronger signals than single words.
            score = sum(len(kw.split()) if kw in question_lower else 0
                        for kw in keywords)
            if score > 0:
                scored.append((score, tool_name))

        # Heuristic: if the question looks like a math expression, boost
        # math_solver even if keyword score is low.
        if re.search(r"[0-9]\s*[\+\-\*\/\^]\s*[0-9]", question):
            scored.append((3, "math_solver"))

        # Sort by score descending, dedupe keeping the best score per tool.
        best: dict[str, int] = {}
        for score, tool_name in scored:
            if tool_name not in best or score > best[tool_name]:
                best[tool_name] = score

        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)

        tool_calls: list[ReActToolCall] = []
        for tool_name, _score in ranked:
            tool_args = self._extract_arguments(tool_name, question)
            tool_calls.append(ReActToolCall(tool_name=tool_name,
                                            arguments=tool_args))

        return tool_calls

    def _extract_arguments(self, tool_name: str, question: str) -> dict[str, Any]:
        """Extract tool arguments from a question using simple heuristics."""
        if tool_name == "math_solver":
            # Extract the part after "what is", "calculate", "solve", etc.
            expression = question
            for prefix in ("what is ", "calculate ", "solve ", "evaluate "):
                idx = question.lower().find(prefix)
                if idx >= 0:
                    expression = question[idx + len(prefix):].strip("? .")
                    break
            # Fall back: extract numbers and operators
            if not expression or len(expression) < 2:
                match = re.search(
                    r"[0-9xX][0-9xX\s\+\-\*\/\^\(\)\.]*",
                    question,
                )
                expression = match.group(0).strip() if match else question
            return {"operation": "evaluate", "expression": expression}

        if tool_name == "science_solve":
            return {"problem": question}

        if tool_name == "knowledge_search":
            return {"query": question}

        if tool_name == "web_search":
            return {"query": question}

        if tool_name == "web_research":
            return {"url": question}

        if tool_name == "assess_source":
            return {"url": question}

        if tool_name == "code_exec":
            return {"code": question}

        return {"query": question}

    @staticmethod
    def _tools_independent(
        call_a: ReActToolCall,
        call_b: ReActToolCall,
    ) -> bool:
        """Return True if two tool calls can run in parallel.

        Tools are independent if:
        * They are different tools with no known dependency, or
        * They are the same tool with different arguments (no shared state).
        """
        if call_a.tool_name == call_b.tool_name:
            # Same tool, different args — independent unless identical.
            return call_a.arguments != call_b.arguments

        # Different tools: check for known dependencies.
        pair = (call_a.tool_name, call_b.tool_name)
        reverse = (call_b.tool_name, call_a.tool_name)
        if pair in _DEPENDENT_TOOL_PAIRS or reverse in _DEPENDENT_TOOL_PAIRS:
            return False

        return True

    def _call_one_tool(
        self,
        call: ReActToolCall,
    ) -> ReActToolResult:
        """Execute a single tool call and wrap the result."""
        try:
            result = execute_tool(call.tool_name, call.arguments)
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}

        succeeded = not (isinstance(result, dict) and bool(result.get("error")))
        observation = self._format_observation(call.tool_name, result)

        return ReActToolResult(
            tool_name=call.tool_name,
            arguments=call.arguments,
            result=result,
            observation=observation,
            succeeded=succeeded,
        )

    def _call_tools_parallel(
        self,
        calls: list[ReActToolCall],
    ) -> list[ReActToolResult]:
        """Execute independent tool calls in parallel, preserving call order."""
        results: list[ReActToolResult | None] = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            future_to_index = {
                pool.submit(self._call_one_tool, call): i
                for i, call in enumerate(calls)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                results[index] = future.result()
        return [r for r in results if r is not None]  # type: ignore[return-value]

    def _call_tools_sequential(
        self,
        calls: list[ReActToolCall],
    ) -> list[ReActToolResult]:
        """Execute tool calls one at a time."""
        return [self._call_one_tool(call) for call in calls]

    def _format_observation(self, tool_name: str, result: Any) -> str:
        """Convert a tool result into a compact observation string."""
        if isinstance(result, dict):
            parts = [f"Tool {tool_name} returned:"]
            if result.get("error"):
                parts.append(f"  error: {result['error']}")
            if result.get("answer"):
                parts.append(f"  answer: {result['answer']}")
            if result.get("result") is not None:
                parts.append(f"  result: {result['result']}")
            if result.get("stdout"):
                parts.append(f"  stdout: {result['stdout'][:1000]}")
            if result.get("stderr"):
                parts.append(f"  stderr: {result['stderr'][:1000]}")
            if result.get("exit_code") is not None:
                parts.append(f"  exit_code: {result['exit_code']}")
            return "\n".join(parts)
        return f"Tool {tool_name} returned: {result}"

    def _synthesize_answer(self, question: str, steps: list[ReActStep]) -> str:
        """Synthesize a final answer from the reasoning steps."""
        # Collect all tool results
        results = []
        for step in steps:
            for tr in step.tool_results:
                if not tr.succeeded:
                    continue
                if tr.result.get("answer"):
                    results.append(f"{tr.tool_name}: {tr.result['answer']}")
                if tr.result.get("result") is not None:
                    results.append(f"{tr.tool_name}: {tr.result['result']}")
                if tr.result.get("value") is not None:
                    results.append(f"{tr.tool_name}: {tr.result['value']}")
                if tr.result.get("stdout"):
                    results.append(f"{tr.tool_name}: {tr.result['stdout']}")

        if results:
            return "\n".join(results)

        # Fall back to the last thought
        if steps:
            return steps[-1].thought or "No answer could be determined."

        return "No answer could be determined."

    def run(self, question: str) -> ReActResult:
        """Run the ReAct loop on a question."""
        steps: list[ReActStep] = []
        tools_used: list[str] = []
        failed_tools: set[str] = set()
        context = question
        start_time = time.time()

        for step_num in range(1, self.config.max_steps + 1):
            step_start = time.time()

            # Think: analyze context and decide on tools
            calls = self._select_tools(context)

            # Don't re-try tools that already failed
            calls = [c for c in calls if c.tool_name not in failed_tools]

            if not calls:
                # No tool relevant — synthesize answer from what we have
                answer = self._synthesize_answer(question, steps)
                steps.append(
                    ReActStep(
                        step=step_num,
                        thought=(
                            f"No further tool needed. Based on observations: {answer}"
                        ),
                        tool_calls=[],
                        tool_results=[],
                        observation=None,
                        is_final=True,
                        duration_seconds=time.time() - step_start,
                    )
                )
                return ReActResult(
                    answer=answer,
                    steps=steps,
                    total_steps=step_num,
                    total_duration_seconds=time.time() - start_time,
                    tools_used=tools_used,
                )

            # Act: call the selected tools (in parallel when independent)
            independent_calls = [
                c for c in calls
                if all(self._tools_independent(c, c2)
                       for c2 in calls if c is not c2)
            ]
            dependent_calls = [c for c in calls if c not in independent_calls]

            if self.config.parallel_tool_calls and independent_calls:
                parallel_results = self._call_tools_parallel(independent_calls)
            else:
                parallel_results = [
                    self._call_one_tool(c) for c in independent_calls
                ]

            # Execute dependent calls sequentially after parallel ones
            sequential_results = [
                self._call_one_tool(c) for c in dependent_calls
            ]

            all_results = parallel_results + sequential_results

            # Track failures and tools used
            for tr in all_results:
                if tr.tool_name not in tools_used:
                    tools_used.append(tr.tool_name)
                if not tr.succeeded:
                    failed_tools.add(tr.tool_name)

            # Observe: combine all results into one observation string
            observation_parts = [tr.observation for tr in all_results]
            observation = "\n".join(observation_parts)

            steps.append(
                ReActStep(
                    step=step_num,
                    thought=(
                        f"Selected {len(calls)} tool(s) to help answer: "
                        f"{question[:80]}..."
                    ),
                    tool_calls=calls,
                    tool_results=all_results,
                    observation=observation,
                    is_final=False,
                    duration_seconds=time.time() - step_start,
                )
            )

            # Feed observation back as context
            context += f"\nObservation: {observation}"

            # If we got a good answer, stop
            has_value = any(
                tr.succeeded and (
                    tr.result.get("answer")
                    or tr.result.get("result") is not None
                    or tr.result.get("value") is not None
                    or tr.result.get("stdout")
                )
                for tr in all_results
            )
            if self.config.stop_on_answer and has_value:
                answer = self._synthesize_answer(question, steps)
                steps[-1].is_final = True
                return ReActResult(
                    answer=answer,
                    steps=steps,
                    total_steps=step_num,
                    total_duration_seconds=time.time() - start_time,
                    tools_used=tools_used,
                )

        # Budget exhausted — synthesize best answer
        answer = self._synthesize_answer(question, steps)
        return ReActResult(
            answer=answer,
            steps=steps,
            total_steps=len(steps),
            total_duration_seconds=time.time() - start_time,
            tools_used=tools_used,
        )


def run_react_agent(
    question: str,
    max_steps: int = 10,
    config: ReActConfig | None = None,
) -> ReActResult:
    """Convenience function: run one ReAct agent on a question."""
    if config is None:
        config = ReActConfig(max_steps=max_steps)
    agent = ReActAgent(config)
    return agent.run(question)
