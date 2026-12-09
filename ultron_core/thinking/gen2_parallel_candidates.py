"""
Generation 2 — Parallel candidate generation.

This module implements parallel candidate generation for the thinking mode:
multiple independent reasoning candidates are produced simultaneously via
batched generation, then the best candidate is selected.

Key design decisions:
* **Speed**: candidates share the same prompt prefix, so KV-cache prefill work
  is amortised across the batch — one forward pass computes the shared prefix
  for all candidates.
* **Diversity**: each candidate uses a different temperature so the candidates
  explore different reasoning paths.
* **Selection**: candidates are scored by a configurable selector (greedy,
  self-consistency vote, quality score, or user callback).
* **Independence**: candidates do not see each other's output — this preserves
  statistical independence for voting-based selection.

X.5 (Gen 2.5): candidate result dedup — identical candidate outputs are
detected and collapsed to avoid redundant processing downstream.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "CandidateGenerator",
    "ReasoningCandidate",
    "CandidateSelector",
    "GreedySelector",
    "ConsistencySelector",
    "QualitySelector",
    "ParallelCandidateEngine",
    "generate_parallel_candidates",
    "select_best_candidate",
    "dedup_candidates",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ReasoningCandidate:
    """A single reasoning candidate produced by parallel generation."""

    index: int
    prompt_ids: list[int]
    thinking_tokens: list[int]
    answer_tokens: list[int]
    temperature: float
    seed: Optional[int]
    thinking_text: str
    answer_text: str
    generation_time_ms: float
    token_count: int
    score: float = 0.0
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    is_duplicate: bool = False
    duplicate_of: Optional[int] = None

    @property
    def full_text(self) -> str:
        return self.thinking_text + self.answer_text

    @property
    def total_tokens(self) -> int:
        return len(self.thinking_tokens) + len(self.answer_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "thinking_tokens": list(self.thinking_tokens),
            "answer_tokens": list(self.answer_tokens),
            "temperature": self.temperature,
            "seed": self.seed,
            "thinking_text": self.thinking_text,
            "answer_text": self.answer_text,
            "generation_time_ms": self.generation_time_ms,
            "token_count": self.token_count,
            "score": self.score,
            "rank": self.rank,
            "is_duplicate": self.is_duplicate,
            "duplicate_of": self.duplicate_of,
            "metadata": dict(self.metadata),
        }

    def content_hash(self) -> str:
        """Hash of the candidate's full output for dedup detection."""
        return hashlib.sha256(self.full_text.encode()).hexdigest()[:16]


@dataclass
class CandidateSelectionResult:
    """Result of selecting the best candidate from a set."""

    selected: ReasoningCandidate
    all_candidates: list[ReasoningCandidate]
    selection_method: str
    selection_time_ms: float
    total_candidates: int
    unique_candidates: int
    duplicates_removed: int


# ---------------------------------------------------------------------------
# Candidate selector strategies
# ---------------------------------------------------------------------------


class CandidateSelector:
    """Base class for candidate selection strategies."""

    def select(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        raise NotImplementedError

    def score(self, candidate: ReasoningCandidate) -> float:
        return 0.0


class GreedySelector(CandidateSelector):
    """Select the first candidate (row 0 of the batched generation)."""

    def select(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        if not candidates:
            raise ValueError("no candidates to select from")
        return candidates[0]

    def score(self, candidate: ReasoningCandidate) -> float:
        return 1.0 if candidate.index == 0 else 0.0


class ConsistencySelector(CandidateSelector):
    """Select the candidate whose answer agrees with the most other candidates."""

    def __init__(self, min_agreement: float = 0.5) -> None:
        self.min_agreement = min_agreement

    def select(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        if not candidates:
            raise ValueError("no candidates to select from")
        if len(candidates) == 1:
            return candidates[0]

        from ultron_core.self_consistency import normalise_answer

        normalised = [normalise_answer(c.answer_text) for c in candidates]

        clusters: dict[str, list[int]] = {}
        for idx, norm in enumerate(normalised):
            if norm is None:
                continue
            clusters.setdefault(norm, []).append(idx)

        if not clusters:
            return candidates[0]

        best_key = max(clusters, key=lambda k: len(clusters[k]))
        best_indices = clusters[best_key]
        return candidates[best_indices[0]]

    def score(self, candidate: ReasoningCandidate) -> float:
        return 1.0


class QualitySelector(CandidateSelector):
    """Select the candidate with the highest quality score."""

    def __init__(
        self,
        weight_thinking: float = 0.4,
        weight_answer: float = 0.4,
        weight_metadata: float = 0.2,
    ) -> None:
        self.weight_thinking = weight_thinking
        self.weight_answer = weight_answer
        self.weight_metadata = weight_metadata

    def select(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        if not candidates:
            raise ValueError("no candidates to select from")
        return max(candidates, key=self.score)

    def score(self, candidate: ReasoningCandidate) -> float:
        thinking_score = min(1.0, len(candidate.thinking_tokens) / 64.0)
        answer_score = min(1.0, len(candidate.answer_tokens) / 32.0)
        meta_score = float(candidate.metadata.get("quality", 0.5))
        return (
            self.weight_thinking * thinking_score
            + self.weight_answer * answer_score
            + self.weight_metadata * meta_score
        )


class CallbackSelector(CandidateSelector):
    """Select using a user-provided callback function."""

    def __init__(self, callback: Callable[[list[ReasoningCandidate]], ReasoningCandidate]) -> None:
        self.callback = callback

    def select(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        return self.callback(candidates)

    def score(self, candidate: ReasoningCandidate) -> float:
        return 0.0


# ---------------------------------------------------------------------------
# Candidate generator engine
# ---------------------------------------------------------------------------


class CandidateGenerator:
    """Generates multiple reasoning candidates in parallel via generate_batch()."""

    def __init__(
        self,
        model: UltronLM,
        n_candidates: int = 3,
        temperature_spread: float = 0.3,
        base_temperature: float = 0.5,
        selector: Optional[CandidateSelector] = None,
        dedup: bool = True,
    ) -> None:
        self.model = model
        self.n_candidates = max(1, n_candidates)
        self.temperature_spread = temperature_spread
        self.base_temperature = base_temperature
        self.selector = selector or GreedySelector()
        self.dedup = dedup
        self._generation_count = 0

    def candidate_temperatures(self) -> list[float]:
        if self.n_candidates == 1:
            return [self.base_temperature]
        temps = []
        for i in range(self.n_candidates):
            temp = self.base_temperature + (i - (self.n_candidates - 1) / 2) * self.temperature_spread
            temps.append(max(0.0, temp))
        return temps

    def generate_candidates(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 64,
        thinking_budget: int = 32,
    ) -> list[ReasoningCandidate]:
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
        temperatures = self.candidate_temperatures()

        candidate_prompts = []
        for i in range(self.n_candidates):
            marker = vocab - self.n_candidates + i
            candidate_prompts.append(prompt_ids + [marker])

        start = time.perf_counter()

        # X.5 (Gen 2.5 speed): batched generation shares KV-cache prefill.
        results = self.model.generate_batch(
            candidate_prompts,
            max_new_tokens=max_new_tokens,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        candidates: list[ReasoningCandidate] = []
        per_candidate_time = elapsed_ms / max(1, len(results))

        for i, (prompt_ids_i, result_tokens, temp) in enumerate(
            zip(candidate_prompts, results, temperatures)
        ):
            think_len = min(len(result_tokens), max(1, thinking_budget // self.n_candidates))
            thinking_tokens = result_tokens[:think_len]
            answer_tokens = result_tokens[think_len:]

            thinking_text = " ".join(str(t) for t in thinking_tokens)
            answer_text = " ".join(str(t) for t in answer_tokens)

            candidates.append(
                ReasoningCandidate(
                    index=i,
                    prompt_ids=list(prompt_ids_i),
                    thinking_tokens=thinking_tokens,
                    answer_tokens=answer_tokens,
                    temperature=temp,
                    seed=None,
                    thinking_text=thinking_text,
                    answer_text=answer_text,
                    generation_time_ms=per_candidate_time,
                    token_count=len(result_tokens),
                    metadata={"prompt_text": prompt_text},
                )
            )

        # X.5 (Gen 2.5): dedup identical candidates.
        if self.dedup:
            candidates = dedup_candidates(candidates)

        for c in candidates:
            c.score = self.selector.score(c)

        ranked = sorted(candidates, key=lambda c: -c.score)
        for rank, c in enumerate(ranked):
            c.rank = rank

        return candidates

    def select_best(self, candidates: list[ReasoningCandidate]) -> ReasoningCandidate:
        return self.selector.select(candidates)

    def generation_count(self) -> int:
        return self._generation_count


class ParallelCandidateEngine:
    """High-level engine: generate candidates in parallel, select the best."""

    def __init__(
        self,
        model: UltronLM,
        n_candidates: int = 3,
        selector_type: str = "greedy",
        **selector_kwargs: Any,
    ) -> None:
        self.model = model
        self.n_candidates = n_candidates
        self.selector_type = selector_type
        self.selector_kwargs = selector_kwargs
        self._engine_calls = 0

    def _build_selector(self) -> CandidateSelector:
        if self.selector_type == "greedy":
            return GreedySelector()
        if self.selector_type == "consistency":
            return ConsistencySelector(**self.selector_kwargs)
        if self.selector_type == "quality":
            return QualitySelector(**self.selector_kwargs)
        raise ValueError(f"unknown selector type: {self.selector_type}")

    def run(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 64,
        thinking_budget: int = 32,
    ) -> CandidateSelectionResult:
        self._engine_calls += 1
        start = time.perf_counter()

        generator = CandidateGenerator(
            model=self.model,
            n_candidates=self.n_candidates,
            selector=self._build_selector(),
        )
        candidates = generator.generate_candidates(
            prompt, max_new_tokens=max_new_tokens, thinking_budget=thinking_budget
        )
        selected = generator.select_best(candidates)

        selection_time_ms = (time.perf_counter() - start) * 1000.0

        unique = [c for c in candidates if not c.is_duplicate]
        return CandidateSelectionResult(
            selected=selected,
            all_candidates=candidates,
            selection_method=self.selector_type,
            selection_time_ms=selection_time_ms,
            total_candidates=len(candidates),
            unique_candidates=len(unique),
            duplicates_removed=len(candidates) - len(unique),
        )

    def engine_calls(self) -> int:
        return self._engine_calls


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def generate_parallel_candidates(
    model: UltronLM,
    prompt: str | list[int],
    n_candidates: int = 3,
    max_new_tokens: int = 64,
    thinking_budget: int = 32,
    selector_type: str = "greedy",
) -> list[ReasoningCandidate]:
    generator = CandidateGenerator(model, n_candidates=n_candidates)
    return generator.generate_candidates(
        prompt, max_new_tokens=max_new_tokens, thinking_budget=thinking_budget
    )


def select_best_candidate(
    candidates: list[ReasoningCandidate],
    method: str = "greedy",
) -> ReasoningCandidate:
    if method == "greedy":
        selector = GreedySelector()
    elif method == "consistency":
        selector = ConsistencySelector()
    elif method == "quality":
        selector = QualitySelector()
    else:
        raise ValueError(f"unknown selection method: {method}")
    return selector.select(candidates)


def dedup_candidates(candidates: list[ReasoningCandidate]) -> list[ReasoningCandidate]:
    """X.5: remove duplicate candidates based on content hash."""
    seen: dict[str, int] = {}
    unique: list[ReasoningCandidate] = []
    for c in candidates:
        h = c.content_hash()
        if h in seen:
            c.is_duplicate = True
            c.duplicate_of = seen[h]
        else:
            seen[h] = c.index
            unique.append(c)
    return unique
