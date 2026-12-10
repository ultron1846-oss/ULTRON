"""
Generation 15 — Multi-agent thinking debate.

Independent agents generate competing reasoning paths; a moderator synthesizes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "AgentResult",
    "DebateResult",
    "DebateModerator",
    "MultiAgentDebateEngine",
    "run_debate",
    "compute_agreement",
    "detect_contradictions",
]


@dataclass
class AgentResult:
    agent_index: int
    temperature: float
    thinking: str
    answer: str
    thinking_tokens: int
    answer_tokens: int
    generation_time_ms: float
    quality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DebateResult:
    n_agents: int
    agent_results: list[AgentResult]
    consensus_reached: bool
    agreement_score: float
    contradictions: list[str]
    moderator_synthesis: str
    final_answer: str
    debate_time_ms: float


class DebateModerator:
    def __init__(self, model: UltronLM) -> None:
        self.model = model
        self._moderation_count = 0

    def moderate(self, agent_results: list[AgentResult], prompt_text: str) -> dict[str, Any]:
        self._moderation_count += 1
        start = time.perf_counter()
        answers = [a.answer for a in agent_results]
        consensus = len(set(answers)) == 1
        agreement = compute_agreement(answers)
        contradictions = detect_contradictions(agent_results)

        lines = ["You are a debate moderator. Here are agents' reasoning and answers:"]
        for agent in agent_results:
            lines.append(f"\n[Agent {agent.agent_index} (temp={agent.temperature})]")
            lines.append(f"Thinking: {agent.thinking}")
            lines.append(f"Answer: {agent.answer}")
        lines.append("\nSynthesize the best answer. Give only the final verified answer.")

        mod_prompt = "\n".join(lines)
        synth_tokens = self.model.generate(
            [ord(c) % self.model.config.vocab_size for c in mod_prompt],
            max_new_tokens=64,
        )
        moderator_synthesis = " ".join(str(t) for t in synth_tokens)

        if consensus:
            final_answer = answers[0]
        else:
            best = max(agent_results, key=lambda a: a.quality_score)
            final_answer = best.answer or moderator_synthesis

        elapsed = (time.perf_counter() - start) * 1000.0
        return {
            "moderator_synthesis": moderator_synthesis,
            "final_answer": final_answer,
            "consensus_reached": consensus,
            "agreement_score": agreement,
            "contradictions": contradictions,
            "moderation_time_ms": elapsed,
        }


class MultiAgentDebateEngine:
    def __init__(
        self,
        model: UltronLM,
        n_agents: int = 3,
        base_temperature: float = 0.3,
        temperature_spread: float = 0.3,
    ) -> None:
        self.model = model
        self.n_agents = max(1, n_agents)
        self.base_temperature = base_temperature
        self.temperature_spread = temperature_spread
        self.moderator = DebateModerator(model)
        self._debate_count = 0

    def agent_temperatures(self) -> list[float]:
        if self.n_agents == 1:
            return [self.base_temperature]
        return [self.base_temperature + i * self.temperature_spread for i in range(self.n_agents)]

    def run(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 64,
        thinking_budget: int = 32,
    ) -> DebateResult:
        self._debate_count += 1
        start = time.perf_counter()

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

        temperatures = self.agent_temperatures()
        agent_results: list[AgentResult] = []

        for i, temp in enumerate(temperatures):
            agent_start = time.perf_counter()
            thinking_tokens = self.model.generate(prompt_ids, max_new_tokens=thinking_budget, temperature=temp)
            thinking_text = " ".join(str(t) for t in thinking_tokens)
            answer_prompt = prompt_ids + thinking_tokens
            answer_tokens = self.model.generate(answer_prompt, max_new_tokens=max_new_tokens, temperature=temp)
            answer_text = " ".join(str(t) for t in answer_tokens)
            agent_results.append(AgentResult(
                agent_index=i,
                temperature=temp,
                thinking=thinking_text,
                answer=answer_text,
                thinking_tokens=len(thinking_tokens),
                answer_tokens=len(answer_tokens),
                generation_time_ms=(time.perf_counter() - agent_start) * 1000.0,
            ))

        moderation = self.moderator.moderate(agent_results, prompt_text)
        elapsed = (time.perf_counter() - start) * 1000.0

        return DebateResult(
            n_agents=self.n_agents,
            agent_results=agent_results,
            consensus_reached=moderation["consensus_reached"],
            agreement_score=moderation["agreement_score"],
            contradictions=moderation["contradictions"],
            moderator_synthesis=moderation["moderator_synthesis"],
            final_answer=moderation["final_answer"],
            debate_time_ms=elapsed,
        )

    def debate_count(self) -> int:
        return self._debate_count


def compute_agreement(answers: list[str]) -> float:
    n = len(answers)
    if n <= 1:
        return 1.0
    agreements = 0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            pairs += 1
            if answers[i] == answers[j]:
                agreements += 1
    return agreements / max(1, pairs)


def detect_contradictions(agent_results: list[AgentResult]) -> list[str]:
    contradictions = []
    answers = [(a.agent_index, a.answer) for a in agent_results]
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            idx_i, ans_i = answers[i]
            idx_j, ans_j = answers[j]
            if ans_i != ans_j:
                contradictions.append(
                    f"agent {idx_i} vs agent {idx_j}: answers differ "
                    f"('{ans_i}' vs '{ans_j}')"
                )
    return contradictions


def run_debate(
    model: UltronLM,
    prompt: str | list[int],
    n_agents: int = 3,
    max_new_tokens: int = 64,
    thinking_budget: int = 32,
) -> DebateResult:
    engine = MultiAgentDebateEngine(model, n_agents=n_agents)
    return engine.run(prompt, max_new_tokens=max_new_tokens, thinking_budget=thinking_budget)
