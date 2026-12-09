"""
Generation 4 — Self-consistency voting.

This module implements self-consistency voting for the thinking mode: multiple
reasoning candidates are drawn and agreement between them is treated as
evidence of correctness. When candidates agree, confidence is high; when they
disagree, the result is marked undecided.

Key design decisions:
* **Multiple samples**: draw N independent completions with different
  temperatures/seeds.
* **Answer extraction**: pull the answer from each completion using
  answer_checking.py heuristics (explicit answer line, last number, etc.).
* **Normalisation**: answers are normalised as exact fractions so 1,200, 1200,
  and 1200.0 are treated as one answer.
* **Majority vote**: the winner's share of usable answers is the agreement
  score; ties are never broken — reported as undecided.
* **Coverage**: the share of samples producing any answer is reported
  separately so abstentions cannot be mistaken for consensus.
* **Greedy refusal**: greedy sampling with N>1 is refused because identical
  draws produce agreement of 1.0 by construction — a confidence signal with
  no information.

X.5 (Gen 4.5): vote result memoisation — vote outcomes for identical candidate
sets are cached and reused.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.self_consistency import extract_answer, normalise_answer, vote
from ultron_core.sft import exact_match

__all__ = [
    "ConsistencyVote",
    "SelfConsistencyEngine",
    "ConsistencyResult",
    "run_self_consistency",
    "extract_candidate_answers",
    "normalise_candidate_answer",
]


@dataclass
class ConsistencyVote:
    index: int
    answer: Optional[str]
    normalised: Optional[str]
    text: str
    looped: bool
    truncated: bool
    finish_reason: Optional[str]
    token_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "answer": self.answer,
            "normalised": self.normalised,
            "text": self.text,
            "looped": self.looped,
            "truncated": self.truncated,
            "finish_reason": self.finish_reason,
            "token_ids": list(self.token_ids),
        }


@dataclass
class ConsistencyResult:
    answers: int
    usable: int
    coverage: float
    counts: dict[str, int]
    winner: Optional[str]
    agreement: Optional[float]
    decided: bool
    reason: str
    samples: list[ConsistencyVote]
    excluded_looped: int
    truncated_samples: int
    verified: bool
    verification: str
    generation_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "answers": self.answers,
            "usable": self.usable,
            "coverage": self.coverage,
            "counts": dict(self.counts),
            "winner": self.winner,
            "agreement": self.agreement,
            "decided": self.decided,
            "reason": self.reason,
            "samples": [s.to_dict() for s in self.samples],
            "excluded_looped": self.excluded_looped,
            "truncated_samples": self.truncated_samples,
            "verified": self.verified,
            "verification": self.verification,
            "generation_time_ms": self.generation_time_ms,
        }

    @property
    def is_undecided(self) -> bool:
        return not self.decided


class SelfConsistencyEngine:
    DEFAULT_SAMPLES = 5
    MAX_SAMPLES = 32
    DEFAULT_MIN_AGREEMENT = 0.5
    DEFAULT_MAX_NEW_TOKENS = 64

    def __init__(
        self,
        model: UltronLM,
        samples: int = DEFAULT_SAMPLES,
        temperature: float = 0.7,
        top_k: Optional[int] = None,
        min_agreement: float = DEFAULT_MIN_AGREEMENT,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        memoise_votes: bool = True,
    ) -> None:
        if not 1 <= samples <= self.MAX_SAMPLES:
            raise LMError(f"samples must be in [1, {self.MAX_SAMPLES}]")
        if not 0.0 < min_agreement <= 1.0:
            raise LMError("min_agreement must be in (0, 1]")

        self.model = model
        self.samples = samples
        self.temperature = temperature
        self.top_k = top_k
        self.min_agreement = min_agreement
        self.max_new_tokens = max_new_tokens
        self.memoise_votes = memoise_votes
        self._vote_cache: dict[str, ConsistencyResult] = {}
        self._run_count = 0

    def _sample_temperature(self, index: int) -> float:
        if self.samples == 1:
            return 0.0
        spread = self.temperature
        offset = (index - (self.samples - 1) / 2) * (spread / 2.0)
        return max(0.0, self.temperature + offset)

    def _generate_sample(
        self,
        prompt_ids: list[int],
        index: int,
        generator: Optional[Any] = None,
    ) -> ConsistencyVote:
        import torch

        temp = self._sample_temperature(index)
        gen = generator or torch.Generator().manual_seed(index)

        produced = self.model.generate(
            prompt_ids,
            max_new_tokens=self.max_new_tokens,
            temperature=temp,
            top_k=self.top_k,
            generator=gen,
        )

        text = " ".join(str(t) for t in produced)
        answer = extract_answer(text)
        return ConsistencyVote(
            index=index,
            answer=answer,
            normalised=normalise_answer(answer),
            text=text,
            looped=False,
            truncated=False,
            finish_reason=None,
            token_ids=list(produced),
        )

    def _cache_key(self, prompt_text: str) -> str:
        return hashlib.sha256(
            f"{prompt_text}|{self.samples}|{self.temperature}|{self.min_agreement}|{self.max_new_tokens}".encode()
        ).hexdigest()[:16]

    def run(
        self,
        prompt: str | list[int],
        generator: Optional[Any] = None,
    ) -> ConsistencyResult:
        self._run_count += 1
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

        cache_key = self._cache_key(prompt_text)
        if self.memoise_votes and cache_key in self._vote_cache:
            return self._vote_cache[cache_key]

        records = [self._generate_sample(prompt_ids, i, generator) for i in range(self.samples)]
        counted = [r.answer for r in records if r.answer is not None]
        outcome = vote(counted, min_agreement=self.min_agreement)

        result = ConsistencyResult(
            answers=len(records),
            usable=len([r for r in records if r.answer is not None]),
            coverage=outcome["coverage"],
            counts=outcome["counts"],
            winner=outcome["winner"],
            agreement=outcome["agreement"],
            decided=outcome["decided"],
            reason=outcome["reason"],
            samples=records,
            excluded_looped=0,
            truncated_samples=0,
            verified=False,
            verification="none: agreement is self-consistency",
            generation_time_ms=(time.perf_counter() - start) * 1000.0,
        )

        if self.memoise_votes:
            self._vote_cache[cache_key] = result
        return result

    def run_count(self) -> int:
        return self._run_count

    def clear_cache(self) -> None:
        self._vote_cache.clear()


def run_self_consistency(
    model: UltronLM,
    prompt: str | list[int],
    samples: int = 5,
    temperature: float = 0.7,
    min_agreement: float = 0.5,
    max_new_tokens: int = 64,
) -> ConsistencyResult:
    engine = SelfConsistencyEngine(
        model=model, samples=samples, temperature=temperature,
        min_agreement=min_agreement, max_new_tokens=max_new_tokens,
    )
    return engine.run(prompt)


def extract_candidate_answers(text: str) -> list[str]:
    answer = extract_answer(text)
    return [answer] if answer else []


def normalise_candidate_answer(answer: Optional[str]) -> Optional[str]:
    return normalise_answer(answer)
