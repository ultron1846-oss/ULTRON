"""Spend compute at inference time instead of hoping one sample is right.

A single greedy sample is one draw from a distribution. Test-time compute turns that into
a search, and search only pays when there is something to check the results against. That
is the whole design here:

* **A verifier is mandatory for selection.** It returns one of three answers - verified,
  refuted, or abstained - and an abstention is not a pass. A verifier that silently called
  unknown answers correct would turn this module into an expensive way to be wrong.
* **Best-of-N stops early.** The first verified candidate ends the search, so an easy
  question costs one sample and only hard ones spend the budget.
* **The critic sees the verdict, not just the draft.** A critique that begins "the tool
  recomputed this and disagreed" is worth more than a generic "check your work".
* **Budgets are spent, not assumed.** Every model call is charged to a
  :class:`CallBudget`. The search stops when the budget runs out - which is what a serving
  system needs - and an attempt to overdraw raises :class:`BudgetError`, so a bug in the
  loop cannot quietly exceed the spend a caller authorised.

Nothing here imports a model. ``solve``, ``critique`` and ``refine`` are callables, which
is what makes the module testable with stubs and usable with the local model, a hosted
API, or a deterministic solver.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .sft import normalise_answer

__all__ = [
    "TestTimeError",
    "BudgetError",
    "Verdict",
    "Candidate",
    "Outcome",
    "CallBudget",
    "arithmetic_verifier",
    "always_abstain",
    "majority",
    "summarise",
    "best_of_n",
    "critic_refine",
    "verifier_critique",
    "ensemble",
]

#: A solver takes (question, temperature) and returns text.
Solver = Callable[[str, float], str]
#: A critic takes (question, draft, verdict) and returns what is wrong with the draft.
Critic = Callable[[str, str, "Verdict"], str]
#: A refiner takes (question, draft, critique) and returns a new draft.
Refiner = Callable[[str, str, str], str]


class TestTimeError(ValueError):
    """A test-time request cannot be honoured."""


class BudgetError(RuntimeError):
    """The call budget is exhausted; continuing would silently change the experiment."""


@dataclass(frozen=True)
class Verdict:
    """What a verifier concluded about one candidate answer."""

    checked: bool
    correct: bool | None
    reason: str
    source: str = "verifier"

    def __post_init__(self) -> None:
        if not self.checked and self.correct is not None:
            raise TestTimeError("an unchecked verdict cannot claim correctness")
        if not isinstance(self.reason, str):
            raise TestTimeError("a verdict needs a reason")

    @property
    def abstained(self) -> bool:
        return not self.checked

    @property
    def score(self) -> float:
        """Selection score: verified 1.0, refuted 0.0, abstained 0.0 without credit."""
        return 1.0 if self.correct is True else 0.0


def _exact_checker(question: str, answer: str) -> Mapping[str, Any]:
    """The repository's exact arithmetic checker, imported on demand.

    Imported here rather than at module scope so the single-file bundle - which
    cannot carry `answer_checking` without renaming six public names in older
    modules - still imports cleanly. A build without the checker abstains; it
    never guesses.
    """
    from importlib import import_module

    module = import_module("ultron_core.answer_checking")
    return module.identify_and_check(question, answer)


def arithmetic_verifier(question: str, answer: str) -> Verdict:
    """Adapt the repository's exact arithmetic checker into a :class:`Verdict`.

    ``identify_and_check`` returns a dictionary with three states. The mapping is
    deliberate: ``verified`` becomes ``correct=True``, a disagreement becomes
    ``correct=False``, and *no checker recognised this* becomes an abstention rather than
    a failure, because a verifier that cannot parse a question has not refuted anything.
    """
    if not isinstance(question, str) or not isinstance(answer, str):
        raise TestTimeError("question and answer must be strings")
    if not answer.strip():
        return Verdict(checked=False, correct=None, reason="empty answer",
                       source="arithmetic")
    try:
        result = _exact_checker(question, answer)
    except ImportError:  # the bundle: no exact checker alongside it
        return Verdict(checked=False, correct=None, source="unavailable",
                       reason="no exact checker in this build; abstaining")
    if not result.get("checked"):
        return Verdict(checked=False, correct=None,
                       reason=str(result.get("reason", "unchecked")), source="arithmetic")
    return Verdict(checked=True, correct=bool(result.get("verified")),
                   reason=str(result.get("reason", "")),
                   source=str(result.get("checker") or "arithmetic"))


def always_abstain(question: str, answer: str) -> Verdict:
    """A verifier for experiments that must not use any checking signal."""
    return Verdict(checked=False, correct=None, reason="abstained by policy", source="none")


@dataclass
class CallBudget:
    """Counts model calls and refuses to exceed them."""

    limit: int
    used: int = 0

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise TestTimeError("a budget needs at least one call")
        if self.used < 0 or self.used > self.limit:
            raise TestTimeError("used calls must lie in [0, limit]")

    def spend(self, amount: int = 1) -> None:
        if amount < 1:
            raise TestTimeError("a call costs at least one unit")
        if self.used + amount > self.limit:
            raise BudgetError(f"budget of {self.limit} calls exhausted at {self.used}")
        self.used += amount

    @property
    def remaining(self) -> int:
        return self.limit - self.used


@dataclass(frozen=True)
class Candidate:
    """One generated answer and what the verifier made of it."""

    text: str
    verdict: Verdict
    source: str = "solver"
    call_index: int = 0

    @property
    def normalised(self) -> str:
        return normalise_answer(self.text)


@dataclass
class Outcome:
    """The chosen answer plus every candidate that was considered."""

    answer: str
    candidates: list[Candidate] = field(default_factory=list)
    calls: int = 0
    strategy: str = "single"

    @property
    def verified(self) -> bool:
        return any(candidate.verdict.correct is True for candidate in self.candidates)

    def matched(self, reference: str) -> bool:
        """Whether any candidate actually equals the reference answer.

        This needs the reference, which is the point: the earlier ``oracle_pass`` returned
        the verifier's own judgement, so it could never disagree with selection and could
        not measure a ceiling at all.
        """
        target = normalise_answer(reference)
        return any(normalise_answer(candidate.text) == target
                   for candidate in self.candidates)

    def summary(self) -> dict[str, float | str | bool]:
        return {
            "strategy": self.strategy,
            "calls": float(self.calls),
            "candidates": float(len(self.candidates)),
            "verified": self.verified,
            "answer": self.answer,
        }


def majority(candidates: Sequence[Candidate]) -> str:
    """The most common normalised answer; ties go to the earliest candidate.

    Ties are broken by first appearance rather than arbitrarily so that the same
    candidates always produce the same answer, which matters when a report compares two
    runs.
    """
    if not candidates:
        raise TestTimeError("no candidates to vote on")
    counts: dict[str, int] = {}
    for candidate in candidates:
        counts[candidate.normalised] = counts.get(candidate.normalised, 0) + 1
    best = max(counts.values())
    for candidate in candidates:
        if counts[candidate.normalised] == best:
            return candidate.text
    raise TestTimeError("unreachable: every candidate was counted")


def best_of_n(
    question: str,
    solve: Solver,
    *,
    n: int = 4,
    temperature: float = 0.8,
    verifier: Callable[[str, str], Verdict] = arithmetic_verifier,
    budget: CallBudget | None = None,
    early_exit: bool = True,
    solve_many: Callable[[str, int, float], list[str]] | None = None,
) -> Outcome:
    """Sample up to ``n`` answers and keep the best verified one.

    With ``early_exit`` the search stops at the first verified answer, so the mean number
    of calls is far below ``n`` on easy questions. Without it every sample is generated,
    which is what an oracle-pass measurement needs.

    ``solve_many`` draws several samples at once, which is how a local model is actually
    fast: one prefill of the question and one batched step per token, instead of n
    prefills. It trades the early exit away - every sample is drawn before verification -
    so it is worth it only when a sample is cheap relative to the whole question.
    """
    if n < 1:
        raise TestTimeError("n must be at least 1")
    if not 0.0 <= temperature <= 4.0:
        raise TestTimeError("temperature must lie in [0, 4]")
    if not callable(solve):
        raise TestTimeError("solve must be callable")
    spent = budget if budget is not None else CallBudget(limit=n if early_exit else n)
    outcome = Outcome(answer="", strategy="best_of_n")
    if solve_many is not None and n > 1:
        wanted = min(n, spent.remaining)
        if wanted >= 1:
            for index, text in enumerate(list(solve_many(question, wanted, temperature))[:wanted]):
                spent.spend()
                verdict = verifier(question, text)
                outcome.candidates.append(Candidate(text=text, verdict=verdict,
                                                    call_index=index))
        outcome.calls = spent.used
        verified = [candidate for candidate in outcome.candidates
                    if candidate.verdict.correct is True]
        outcome.answer = verified[0].text if verified else majority(outcome.candidates)
        return outcome
    for index in range(n):
        if spent.remaining < 1:
            break
        spent.spend()
        text = solve(question, temperature)
        verdict = verifier(question, text)
        candidate = Candidate(text=text, verdict=verdict, call_index=index)
        outcome.candidates.append(candidate)
        if early_exit and verdict.correct is True:
            outcome.answer = text
            break
    outcome.calls = spent.used
    if not outcome.answer:
        # A verified candidate always beats a plurality: two identical wrong answers are
        # not evidence, and the entire point of paying for the verifier is to prefer it.
        verified = [candidate for candidate in outcome.candidates
                    if candidate.verdict.correct is True]
        outcome.answer = verified[0].text if verified else majority(outcome.candidates)
    return outcome


def critic_refine(
    question: str,
    generate: Solver,
    critique: Critic,
    refine: Refiner,
    *,
    rounds: int = 2,
    temperature: float = 0.0,
    verifier: Callable[[str, str], Verdict] = arithmetic_verifier,
    budget: CallBudget | None = None,
) -> Outcome:
    """Draft, attack, revise - stopping as soon as the verifier agrees.

    The critic is handed the verdict so that a refutation is part of the critique text.
    A loop whose critic never learns the answer was wrong can talk for ten rounds without
    moving.
    """
    if rounds < 0:
        raise TestTimeError("rounds cannot be negative")
    for function, name in ((generate, "generate"), (critique, "critique"), (refine, "refine")):
        if not callable(function):
            raise TestTimeError(f"{name} must be callable")
    spent = budget if budget is not None else CallBudget(limit=1 + 2 * rounds)
    outcome = Outcome(answer="", strategy="critic_refine")

    spent.spend()
    draft = generate(question, temperature)
    verdict = verifier(question, draft)
    outcome.candidates.append(Candidate(text=draft, verdict=verdict, source="draft"))

    for round_index in range(rounds):
        if verdict.correct is True:
            break
        if spent.remaining < 2:
            break
        spent.spend()
        review = critique(question, draft, verdict)
        spent.spend()
        draft = refine(question, draft, review)
        verdict = verifier(question, draft)
        outcome.candidates.append(
            Candidate(text=draft, verdict=verdict, source=f"refine_{round_index + 1}")
        )

    # A later, refuted revision must not overwrite an earlier draft that verified.
    verified = [candidate for candidate in outcome.candidates
                if candidate.verdict.correct is True and candidate.text.strip()]
    outcome.answer = verified[0].text if verified else draft
    outcome.calls = spent.used
    return outcome


def verifier_critique(question: str, draft: str, verdict: Verdict) -> str:
    """Turn a verdict into the critique a reviser can act on.

    Without this adapter every caller invents its own wording, and a refutation can fail to
    reach the critic at all - a loop that never learns the answer was wrong can talk for ten
    rounds without moving.
    """
    checked = "the checker recomputed it" if verdict.checked else "no checker covers it"
    if verdict.correct is True:
        return f"The answer {draft!r} is correct ({checked}); keep it."
    if verdict.correct is False:
        return (f"The answer {draft!r} is wrong ({checked}; {verdict.reason}). "
                f"Answer {question.strip()!r} again with a single exact value.")
    return (f"The answer {draft!r} could not be verified ({checked}). "
            "Give one numeric value and nothing else.")


def ensemble(
    question: str,
    solvers: Mapping[str, Solver],
    *,
    verifier: Callable[[str, str], Verdict] = arithmetic_verifier,
    budget: CallBudget | None = None,
    order: Sequence[str] | None = None,
) -> Outcome:
    """Ask several independent solvers and keep the first verified answer.

    This is the honest form of "route to several models": the solvers are named callables,
    so the same code drives the local model, the exact engine, or anything else a caller
    registers. When no solver is verified, the majority of their answers wins.
    """
    if not solvers:
        raise TestTimeError("an ensemble needs at least one solver")
    names = list(order) if order else list(solvers)
    missing = [name for name in names if name not in solvers]
    if missing:
        raise TestTimeError(f"unknown solvers in order: {missing}")
    spent = budget if budget is not None else CallBudget(limit=len(names))
    outcome = Outcome(answer="", strategy="ensemble")
    for index, name in enumerate(names):
        if spent.remaining < 1:
            break
        spent.spend()
        text = solvers[name](question, 0.0)
        verdict = verifier(question, text)
        outcome.candidates.append(
            Candidate(text=text, verdict=verdict, source=name, call_index=index)
        )
        if verdict.correct is True:
            outcome.answer = text
            break
    outcome.calls = spent.used
    if not outcome.answer:
        verified = [candidate for candidate in outcome.candidates
                    if candidate.verdict.correct is True]
        outcome.answer = verified[0].text if verified else majority(outcome.candidates)
    return outcome


#: Answers are compared after normalisation, so a stray full stop does not split a vote.
_ANSWER_PATTERN = re.compile(r"\s+")


def summarise(outcomes: Sequence[Outcome]) -> dict[str, float]:
    """Aggregate a batch of outcomes into the numbers a report quotes."""
    if not outcomes:
        raise TestTimeError("no outcomes to summarise")
    total = len(outcomes)
    return {
        "questions": float(total),
        "verified_rate": sum(1 for outcome in outcomes if outcome.verified) / total,
        "mean_calls": sum(outcome.calls for outcome in outcomes) / total,
        "max_calls": float(max(outcome.calls for outcome in outcomes)),
    }
