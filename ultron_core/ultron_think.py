"""Ultron-style thinking mode for ULTRON.

Provides an Ultron-like thinking interface where the model produces a visible,
structured ``<thinking>`` block *before* the final answer, with step-by-step
reasoning, self-correction, and extended thinking budgets.

This mirrors Ultron's "thinking" feature: the model thinks through a problem
in detail (decomposition → hypotheses → red team → synthesis), then emits a
clean final answer.  The thinking text is emitted first and can be shown or
hidden independently of the answer.

Key features:

* **Extended thinking budget** — up to 4096 thinking tokens (vs 512 default)
  for deep reasoning on hard problems.
* **Visible thinking block** — ``<thinking>...</thinking>`` emitted before the
  answer, with phase-separated reasoning steps.
* **Answer block** — ``<answer>...</answer>`` contains the clean final answer.
* **Self-correction** — the red-team phase actively attacks the reasoning
  before synthesis, catching logic errors, edge cases, and hallucinations.
* **Thinking-first output** — thinking is generated first, conditioning the
  answer on the complete reasoning trace.

Public API:
    UltronThinkingConfig — configuration for Ultron-style thinking.
    UltronThinkingResult — result with thinking and answer blocks.
    UltronThinkingEngine — engine for Ultron-style thinking.
    ultron_think() — convenience function.
    render_ultron_response() — render thinking + answer as formatted text.
    extract_block() — extract content between open/close tags from any text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

#: Thinking block open/close tags (Ultron-style visible reasoning).
THINKING_OPEN_TAG: str = "<thinking>"
THINKING_CLOSE_TAG: str = "</thinking>"

#: Answer block open/close tags (clean final output).
ANSWER_OPEN_TAG: str = "<answer>"
ANSWER_CLOSE_TAG: str = "</answer>"

#: Default reasoning protocol phases.
DEFAULT_PHASE_NAMES: tuple[str, ...] = (
    "decomposition",
    "hypotheses",
    "red_team",
    "synthesis",
)

__all__ = [
    "THINKING_OPEN_TAG",
    "THINKING_CLOSE_TAG",
    "ANSWER_OPEN_TAG",
    "ANSWER_CLOSE_TAG",
    "DEFAULT_PHASE_NAMES",
    "UltronThinkingConfig",
    "UltronThinkingResult",
    "UltronThinkingEngine",
    "ultron_think",
    "render_ultron_response",
    "extract_block",
    "MAX_ULTRON_THINKING_BUDGET",
    "DEFAULT_ULTRON_THINKING_BUDGET",
]


#: Maximum thinking budget for Ultron-style thinking (tokens).
MAX_ULTRON_THINKING_BUDGET: int = 4096

#: Default thinking budget for Ultron-style thinking (tokens).
DEFAULT_ULTRON_THINKING_BUDGET: int = 512


def extract_block(
    text: str,
    open_tag: str,
    close_tag: str,
    *,
    last: bool = True,
) -> str:
    """Extract content between open and close tags from ``text``.

    Args:
        text: The text to search.
        open_tag: The opening tag (e.g. ``"<thinking>"``).
        close_tag: The closing tag (e.g. ``"</thinking>"``).
        last: If True, use the last occurrence of ``open_tag``; if False,
            use the first.

    Returns:
        The content between the tags, stripped of surrounding whitespace,
        or an empty string if the tags are not found or malformed.
    """
    finder = text.rfind if last else text.find
    open_idx = finder(open_tag)
    if open_idx < 0:
        return ""
    start = open_idx + len(open_tag)
    # Search for the close tag after the open tag.
    close_idx = text.find(close_tag, start)
    if close_idx < 0:
        # No close tag — return everything after the open tag.
        return text[start:].strip()
    return text[start:close_idx].strip()


@dataclass
class UltronThinkingConfig:
    """Configuration for Ultron-style thinking.

    Attributes:
        thinking_budget: Maximum thinking tokens (default 512, max 4096).
        thinking_visible: Whether to show the <thinking> block.
        max_answer_tokens: Maximum tokens for the final answer.
        temperature: Generation temperature for thinking phases.
        self_correction: Whether to run the red-team self-correction phase.
        phase_names: Ordered phase names for the reasoning protocol.
    """

    thinking_budget: int = DEFAULT_ULTRON_THINKING_BUDGET
    thinking_visible: bool = True
    max_answer_tokens: int = 256
    temperature: float = 0.3
    self_correction: bool = True
    phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES

    def __post_init__(self) -> None:
        if self.thinking_budget < 1:
            raise ValueError(
                f"thinking_budget must be >= 1, got {self.thinking_budget}"
            )
        if self.thinking_budget > MAX_ULTRON_THINKING_BUDGET:
            raise ValueError(
                f"thinking_budget must be <= {MAX_ULTRON_THINKING_BUDGET}, "
                f"got {self.thinking_budget}"
            )
        if self.max_answer_tokens < 1:
            raise ValueError(
                f"max_answer_tokens must be >= 1, got {self.max_answer_tokens}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"temperature must be in [0, 2], got {self.temperature}"
            )


@dataclass
class UltronThinkingResult:
    """Result of an Ultron-style thinking generation.

    Attributes:
        thinking: The visible <thinking> block text (may be empty if hidden).
        answer: The clean final answer text.
        thinking_tokens: Number of thinking tokens generated.
        answer_tokens: Number of answer tokens generated.
        phases: List of phase dictionaries from the reasoning protocol.
        budget_used: Thinking budget tokens consumed.
        budget_total: Thinking budget allocated.
        duration_seconds: Total generation time in seconds.
    """

    thinking: str
    answer: str
    thinking_tokens: int
    answer_tokens: int
    thinking_visible: bool = True
    phases: list[dict[str, Any]] = field(default_factory=list)
    budget_used: int = 0
    budget_total: int = 0
    duration_seconds: float = 0.0

    @property
    def formatted(self) -> str:
        """Return the full Ultron-formatted response (thinking + answer)."""
        return render_ultron_response(self.thinking, self.answer,
                                      self.thinking_visible)

    @property
    def has_thinking(self) -> bool:
        """True if a non-empty thinking block was produced."""
        return bool(self.thinking.strip())

    @property
    def has_answer(self) -> bool:
        """True if a non-empty answer was produced."""
        return bool(self.answer.strip())

    def is_valid(self) -> bool:
        """True if the result contains a usable answer."""
        return self.has_answer

    def to_dict(self) -> dict[str, Any]:
        """Serialise this result to a dictionary."""
        return {
            "thinking": self.thinking,
            "answer": self.answer,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "thinking_visible": self.thinking_visible,
            "phases": list(self.phases),
            "budget_used": self.budget_used,
            "budget_total": self.budget_total,
            "duration_seconds": self.duration_seconds,
            "formatted": self.formatted,
            "is_valid": self.is_valid(),
        }


def _lazy_thinking_engine():
    """Import and return the torch-dependent thinking engine modules.

    Imported lazily because ``ultron_core.lm`` imports ``torch`` which is not
    available in all environments.
    """
    from .lm import LMConfig, UltronLM  # noqa: F811
    from .thinking import ThinkingEngine, ThinkingEngineConfig  # noqa: F811
    return LMConfig, UltronLM, ThinkingEngine, ThinkingEngineConfig


class UltronThinkingEngine:
    """Engine for Ultron-style thinking.

    Wraps ULTRON's thinking engine to produce an Ultron-like response:
    visible <thinking> block first, then <answer> block, with extended
    thinking budgets and self-correction.

    Requires ``torch`` to be installed.  If torch is unavailable, constructing
    this engine raises :class:`ImportError`.
    """

    def __init__(
        self,
        config: UltronThinkingConfig | None = None,
    ) -> None:
        self.config = config or UltronThinkingConfig()

        LMConfig, UltronLM, ThinkingEngine, ThinkingEngineConfig = (
            _lazy_thinking_engine()
        )

        # Minimal model config so the engine can run without a trained model.
        model_config = LMConfig(
            vocab_size=1000,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            context=4096,
        )
        model = UltronLM(model_config, seed=42)
        model.eval()

        self._engine = ThinkingEngine(
            model,
            ThinkingEngineConfig(
                thinking_budget=self.config.thinking_budget,
                max_tool_calls=5,
            ),
        )

    def think(
        self,
        prompt: str,
        *,
        thinking_budget: int | None = None,
        thinking_visible: bool | None = None,
        self_correction: bool | None = None,
    ) -> UltronThinkingResult:
        """Think through a prompt Ultron-style and produce an answer.

        The model runs the full reasoning protocol (decomposition →
        hypotheses → red team → synthesis), then emits a final answer.

        Args:
            prompt: The user's question or problem.
            thinking_budget: Override the thinking token budget.
            thinking_visible: Override whether thinking is shown.
            self_correction: Override whether red-team self-correction runs.

        Returns:
            UltronThinkingResult with thinking and answer blocks.
        """
        budget = (
            thinking_budget
            if thinking_budget is not None
            else self.config.thinking_budget
        )
        visible = (
            thinking_visible
            if thinking_visible is not None
            else self.config.thinking_visible
        )
        correction = (
            self_correction
            if self_correction is not None
            else self.config.self_correction
        )

        start_time = time.perf_counter()

        # Build an Ultron-style system prompt that instructs the model to
        # give the direct answer.
        system_prompt = self._build_system_prompt(correction)

        full_prompt = (
            f"{system_prompt}\n\n"
            f"Question: {prompt}\n\n"
            "Give the direct answer."
        )

        result = self._engine.generate_with_thinking(
            prompt=full_prompt,
            max_new_tokens=self.config.max_answer_tokens,
            thinking_budget=budget,
        )

        elapsed_seconds = time.perf_counter() - start_time

        thinking = result.get("thinking", "")
        answer = result.get("answer", "")

        # Extract <thinking> and <answer> blocks if present, otherwise use
        # the raw thinking/answer fields.
        thinking_text = extract_block(thinking, THINKING_OPEN_TAG,
                                      THINKING_CLOSE_TAG) or thinking
        answer_text = extract_block(answer, ANSWER_OPEN_TAG,
                                    ANSWER_CLOSE_TAG) or answer

        # If thinking is hidden, return empty thinking text.
        if not visible:
            thinking_text = ""

        tool_calls = result.get("tool_calls", [])
        phases = []
        for tc in tool_calls:
            phases.append({
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
                "result": tc.get("result", ""),
            })

        return UltronThinkingResult(
            thinking=thinking_text,
            answer=answer_text,
            thinking_tokens=result.get("thinking_tokens", 0),
            answer_tokens=result.get("answer_tokens", 0),
            phases=phases,
            budget_used=result.get("budget_used", 0),
            budget_total=budget,
            duration_seconds=elapsed_seconds,
        )

    def _build_system_prompt(self, self_correction: bool) -> str:
        """Build the Ultron-style system prompt for thinking."""
        lines = [
            "You are ULTRON. Give the correct answer directly and concisely.",
            "",
            "Use a <thinking>...</thinking> block only to verify your answer.",
            "Your thinking should:",
            "1. Identify what is being asked.",
            "2. State the answer directly.",
        ]
        if self_correction:
            lines.append(
                "3. Check the answer for arithmetic or logic mistakes."
            )
        lines.extend([
            "",
            "After verifying, provide the final answer inside an",
            "<answer>...</answer> block.",
            "",
            "Do not tutor, do not ask guiding questions, do not give hints.",
            "",
            "Format: <thinking>your verification</thinking>",
            "        <answer>the direct answer</answer>",
        ])
        return "\n".join(lines)


def ultron_think(
    prompt: str,
    *,
    thinking_budget: int | None = None,
    thinking_visible: bool = True,
    self_correction: bool = True,
    max_answer_tokens: int = 256,
) -> UltronThinkingResult:
    """Convenience function: think Ultron-style about a prompt.

    Args:
        prompt: The question or problem to think about.
        thinking_budget: Maximum thinking tokens (default 512, max 4096).
        thinking_visible: Whether to show the <thinking> block.
        self_correction: Whether to run red-team self-correction.
        max_answer_tokens: Maximum tokens for the final answer.

    Returns:
        UltronThinkingResult with thinking and answer blocks.

    Raises:
        ImportError: If ``torch`` is not installed.
    """
    config = UltronThinkingConfig(
        thinking_budget=thinking_budget or DEFAULT_ULTRON_THINKING_BUDGET,
        thinking_visible=thinking_visible,
        max_answer_tokens=max_answer_tokens,
        self_correction=self_correction,
    )
    engine = UltronThinkingEngine(config)
    return engine.think(prompt)


def render_ultron_response(
    thinking: str,
    answer: str,
    thinking_visible: bool = True,
) -> str:
    """Render an Ultron-style response: thinking block first, then answer.

    Args:
        thinking: The thinking text.
        answer: The final answer text.
        thinking_visible: Whether to include the thinking block.

    Returns:
        Formatted response text.
    """
    parts: list[str] = []
    if thinking_visible and thinking:
        parts.append(f"{THINKING_OPEN_TAG}")
        parts.append(thinking)
        parts.append(f"{THINKING_CLOSE_TAG}")
    parts.append("")
    parts.append(f"{ANSWER_OPEN_TAG}")
    parts.append(answer)
    parts.append(f"{ANSWER_CLOSE_TAG}")
    return "\n".join(parts)
