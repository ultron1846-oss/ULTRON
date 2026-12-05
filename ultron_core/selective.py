"""Answer only what can be verified, and say so when nothing can be.

A model that is right 88% of the time is awkward to deploy: the user cannot tell which
12% is wrong. Verification changes what can be claimed. If every answer is checked before
it is reported, the system can state a **precision at a coverage** - "it answers 88% of
questions and every answer it gives is correct" - which is a property a caller can act on.

Abstaining is the honest failure mode. It is not "the model failed quietly"; it is a
reported refusal with a stated reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .answer_checking import expected_answer
from .sft import exact_match, normalise_answer
from .test_time import (
    CallBudget,
    Verdict,
    arithmetic_verifier,
    best_of_n,
    verifier_critique,
)

__all__ = [
    "SelectiveAnswer",
    "SelectiveError",
    "answer_with_engine",
    "answer_with_guarantee",
    "repair_loop",
    "risk_coverage",
]


class SelectiveError(ValueError):
    """A selective answer cannot be produced from the arguments given."""


@dataclass(frozen=True)
class SelectiveAnswer:
    """An answer that survived verification, or an explicit refusal."""

    question: str
    text: str | None
    verified: bool
    calls: int
    reason: str

    @property
    def abstained(self) -> bool:
        return self.text is None

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise SelectiveError("question cannot be empty")
        if self.text is None and self.verified:
            raise SelectiveError("a refusal cannot be marked verified")
        if self.text is not None and not self.verified:
            raise SelectiveError("an answer is only returned once it is verified")
        if self.calls < 0:
            raise SelectiveError("calls cannot be negative")


def answer_with_guarantee(
    question: str,
    solve: Callable[[str, float], str],
    *,
    n: int = 5,
    temperature: float = 0.8,
    verifier: Callable[[str, str], Verdict] = arithmetic_verifier,
    budget: CallBudget | None = None,
    greedy_first: bool = True,
    solve_many: Callable[[str, int, float], list[str]] | None = None,
    draft: str | None = None,
) -> SelectiveAnswer:
    """Sample up to ``n`` candidates and return the first one the verifier accepts.

    When nothing verifies, return a refusal rather than the best guess. The verifier is
    the caller's, so this is a scaffold around whatever checking actually exists - for
    arithmetic it is the exact engine, for other work it would be tests or a schema.
    """
    if n < 1:
        raise SelectiveError("n must be at least 1")

    calls = 0
    if greedy_first and draft is not None:
        # A caller that already produced the greedy answer - for a whole test set in one
        # batched pass - hands it over instead of making the loop re-generate it.
        calls += 1
        verdict = verifier(question, draft)
        if verdict.checked and verdict.correct and draft.strip():
            return SelectiveAnswer(question, draft, True, calls, "verified by the checker")
        n -= 1
        if n < 1:
            return SelectiveAnswer(question, None, False, calls,
                                   "the greedy answer failed verification")
    elif greedy_first:
        # The greedy answer is the one the model is most confident in. Sampling at a
        # temperature can lose it, so it is tried first and the budget spent on it.
        draft = solve(question, 0.0)
        calls += 1
        verdict = verifier(question, draft)
        if verdict.checked and verdict.correct and draft.strip():
            return SelectiveAnswer(question, draft, True, calls, "verified by the checker")
        n -= 1
        if n < 1:
            reason = ("the greedy answer failed verification" if draft.strip()
                      else "no candidate was produced")
            return SelectiveAnswer(question, None, False, calls, reason)

    outcome = best_of_n(
        question, solve, n=n, temperature=temperature, verifier=verifier,
        budget=budget or CallBudget(limit=n), early_exit=True, solve_many=solve_many,
    )
    calls += outcome.calls
    if outcome.verified and outcome.answer.strip():
        return SelectiveAnswer(question, outcome.answer, True, calls,
                               "verified by the checker")
    reason = ("no candidate passed verification" if outcome.candidates
              else "no candidates were produced")
    return SelectiveAnswer(question, None, False, calls, reason)


def risk_coverage(
    results: Sequence[tuple[SelectiveAnswer, str]],
) -> dict[str, float | int]:
    """Precision among answered questions, and the fraction answered at all.

    This pair is the actual claim. Precision alone hides renaming refusals as failures;
    coverage alone hides wrong answers.
    """
    if not results:
        raise SelectiveError("nothing to score")
    answered = [(answer, reference) for answer, reference in results if not answer.abstained]
    correct = sum(1 for answer, reference in answered
                  if exact_match(answer.text or "", reference))
    total = len(results)
    return {
        "total": total,
        "answered": len(answered),
        "correct": correct,
        "coverage": len(answered) / total,
        "precision": correct / len(answered) if answered else 0.0,
        "accuracy": correct / total,
    }


def answer_with_engine(
    question: str,
    solve: Callable[[str, float], str],
    **kwargs,
) -> SelectiveAnswer:
    """Let the exact engine answer when it can, and the model only when it cannot.

    A calculator is not a weaker model; it is a different tool. Asking the language model
    to add two numbers when the engine can do it exactly is a mistake the scaffold should
    not make, so the engine goes first and the model handles what the engine refuses.
    """
    computed = expected_answer(question)
    if computed is not None:
        return SelectiveAnswer(question, computed, True, 0, "computed by the exact engine")
    return answer_with_guarantee(question, solve, **kwargs)


def repair_loop(
    question: str,
    solve: Callable[[str, float], str],
    *,
    n: int = 5,
    temperature: float = 0.8,
    escalate: float = 0.4,
    verifier: Callable[[str, str], Verdict] = arithmetic_verifier,
    budget: CallBudget | None = None,
) -> SelectiveAnswer:
    """Sample, verify, and retry without ever repeating an answer that already failed.

    The repair here is a resample at a higher temperature rather than a rewrite, because
    that is what a 796K-parameter model can act on: prose critique is not something it can
    follow. What the loop does add is memory - a refuted answer is not proposed twice - and
    an escalating temperature, so a confidently wrong answer is not reproduced five times.
    """
    if n < 1:
        raise SelectiveError("n must be at least 1")
    if escalate < 0:
        raise SelectiveError("escalate cannot be negative")
    spent = budget if budget is not None else CallBudget(limit=n)
    tried: set[str] = set()
    calls = 0
    last_critique = "no candidate was produced"
    for index in range(n):
        if spent.remaining < 1:
            break
        spent.spend()
        heat = 0.0 if index == 0 else min(temperature + escalate * (index - 1), 1.6)
        draft = solve(question, heat)
        calls += 1
        key = normalise_answer(draft)
        if draft.strip() and key in tried:
            continue
        tried.add(key)
        verdict = verifier(question, draft)
        if verdict.checked and verdict.correct and draft.strip():
            return SelectiveAnswer(question, draft, True, calls, "verified by the checker")
        last_critique = verifier_critique(question, draft, verdict)
    return SelectiveAnswer(question, None, False, calls, f"refused: {last_critique}")
