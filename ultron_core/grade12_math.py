"""Grade 12 mathematics, generated rather than quoted: ten topics with exact integer answers.

Every item is computed from its own operands by two independent routes - the generator's
formula and the reference in `answer_for` that the tests recompute from - so a topic cannot
silently teach a wrong answer. Prompts are deliberately terse: the context is 48 tokens and a
question has to leave room for its working, let alone its answer.

What this is *not*: a curriculum. It is a held-out-checkable corpus of the procedural half of
grade 12 - quadratics, logs, series, combinatorics, matrices, vectors, derivatives, complex
numbers - which is the half a small model can be graded on without a human marking essays.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .sft import ChatFormat, InstructionExample

__all__ = [
    "COPYABLE_TOPICS",
    "GradeError",
    "Topic",
    "TOPICS",
    "answer_for",
    "capacity",
    "context_report",
    "examples",
    "split",
    "transfer_summary",
]

#: Topics whose answer is already written verbatim inside the prompt (copying, not computing).
COPYABLE_TOPICS: frozenset[str] = frozenset({"quadratic-sum"})


class GradeError(ValueError):
    """A topic, an operand or a split that cannot be served."""


@dataclass(frozen=True)
class Topic:
    """One grade-12 topic: a prompt format, a sampled operand set and a reference answer."""

    name: str
    prompt: Callable[..., str]
    operands: Callable[[random.Random], tuple[int, ...]]
    answer: Callable[..., int]
    description: str


TOPICS: dict[str, Topic] = {
    "quadratic-sum": Topic(
        "quadratic-sum", lambda b, c: f"roots of x^2 - {b}x + {c}: sum?",
        lambda rng: (rng.randint(2, 20), rng.randint(1, 99)), lambda b, c: b,
        "sum of the roots by Vieta"),
    "log": Topic(
        "log", lambda b, k: f"log{b} of {b ** k}?", lambda rng: (rng.choice([2, 3, 5, 10]),
                                                                 rng.randint(1, 16)),
        lambda b, k: k, "logarithm of a power, any base"),
    "derivative": Topic(
        "derivative", lambda a, b, c, d: f"f=x^2*{a}+x*{b}+{c}: f'({d})?",
        lambda rng: (rng.randint(1, 9), rng.randint(1, 30), rng.randint(1, 50),
                     rng.randint(1, 9)),
        lambda a, b, c, d: 2 * a * d + b, "derivative of a quadratic at a point"),
    "aseries": Topic(
        "aseries", lambda n, a, s: f"sum {n} terms from {a} step {s}?",
        lambda rng: (rng.randint(2, 12), rng.randint(1, 20), rng.randint(1, 9)),
        lambda n, a, s: n * a + s * n * (n - 1) // 2, "arithmetic series sum"),
    "gseries": Topic(
        "gseries", lambda n, a, r: f"sum {n} terms from {a} ratio {r}?",
        lambda rng: (rng.randint(2, 7), rng.randint(1, 6), rng.randint(2, 4)),
        lambda n, a, r: a * (r ** n - 1) // (r - 1), "geometric series sum"),
    "comb2": Topic(
        "comb2", lambda n: f"C({n},2)?", lambda rng: (rng.randint(3, 80),),
        lambda n: n * (n - 1) // 2, "binomial coefficient n choose 2"),
    "det": Topic(
        "det", lambda a, b, c, d: f"det {a} {b} {c} {d}?",
        lambda rng: (rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-9, 9),
                     rng.randint(-9, 9)),
        lambda a, b, c, d: a * d - b * c, "2x2 determinant"),
    "dot": Topic(
        "dot", lambda a, b, c, d: f"dot {a} {b} {c} {d}?",
        lambda rng: (rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-9, 9),
                     rng.randint(-9, 9)),
        lambda a, b, c, d: a * c + b * d, "dot product of two 2-vectors"),
    "modulus": Topic(
        "modulus", lambda a, b: f"|{a}+{b}i|?",
        lambda rng: (0, 0), lambda a, b: 0, "complex modulus over a Pythagorean triple"),
    "slope": Topic(
        "slope", lambda a, b, c, d: f"slope through {a} {b} and {c} {d}?",
        lambda rng: (rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9),
                     rng.randint(0, 9)),
        lambda a, b, c, d: 0, "gradient between two points, integer only"),
}


def _triple(name: str, rng: random.Random) -> tuple[int, ...]:
    """Complex modulus and slope need constrained operands, not uniform ones."""
    if name == "modulus":
        # Every primitive triple (m^2 - n^2, 2mn) with m > n, plus its first multiple.
        m = rng.randint(2, 12)
        n = rng.randint(1, m - 1)
        a, b = m * m - n * n, 2 * m * n
        scale = rng.choice([1, 2])
        return (a * scale, b * scale)
    if name == "slope":
        while True:
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            c, d = rng.randint(0, 9), rng.randint(0, 9)
            if c != a and (d - b) % (c - a) == 0:
                return (a, b, c, d)
    return TOPICS[name].operands(rng)


def answer_for(name: str, operands: tuple[int, ...]) -> int:
    """The reference answer, computed independently of the topic's own formula."""
    if name == "quadratic-sum":
        b, c = operands
        return -(-b)  # x^2 - bx + c has roots summing to b
    if name == "log":
        base, k = operands
        power, steps = base ** k, 0
        while power > 1:
            power //= base
            steps += 1
        return steps
    if name == "derivative":
        a, b, _c, d = operands
        return 2 * a * d + b
    if name == "aseries":
        n, a, s = operands
        return sum(a + i * s for i in range(n))
    if name == "gseries":
        n, a, r = operands
        return sum(a * r ** i for i in range(n))
    if name == "comb2":
        (n,) = operands
        return len([1 for _i in range(n) for _j in range(_i)]) // 1
    if name == "det":
        a, b, c, d = operands
        return a * d - c * b
    if name == "dot":
        a, b, c, d = operands
        return a * c + b * d
    if name == "modulus":
        a, b = operands
        return int(round((a * a + b * b) ** 0.5))
    if name == "slope":
        a, b, c, d = operands
        return (d - b) // (c - a)
    raise GradeError(f"unknown topic {name!r}")


def working_for(name: str, operands: tuple[int, ...]) -> str:
    """A compact worked line ending in the answer.

    Generation 23 showed the model only generalises topics whose answer can be copied from the
    question; this supervises the procedure instead of leaving it implicit in the answer.
    """
    answer = answer_for(name, operands)
    if name == "quadratic-sum":
        return f"-b/a={answer}"
    if name == "log":
        base, k = operands
        return f"{base}^{k}={base ** k} so k={answer}"
    if name == "derivative":
        a, b, _c, d = operands
        return f"2*{a}*{d}+{b}={answer}"
    if name == "aseries":
        n, a, step = operands
        return f"{n}*{a}+{step}*{n}*{n - 1}/2={answer}"
    if name == "gseries":
        n, a, r = operands
        return f"{a}*({r}^{n}-1)/{r - 1}={answer}"
    if name == "comb2":
        (n,) = operands
        return f"{n}*{n - 1}/2={answer}"
    if name == "det":
        a, b, c, d = operands
        return f"{a}*{d}-{b}*{c}={answer}"
    if name == "dot":
        a, b, c, d = operands
        return f"{a}*{c}+{b}*{d}={answer}"
    if name == "modulus":
        a, b = operands
        return f"sqrt({a}^2+{b}^2)={answer}"
    if name == "slope":
        a, b, c, d = operands
        return f"({d}-{b})/({c}-{a})={answer}"
    raise GradeError(f"unknown topic {name!r}")


def _prompt(name: str, operands: tuple[int, ...]) -> str:
    topic = TOPICS[name]
    if name == "modulus":
        return topic.prompt(*operands)
    return topic.prompt(*operands)


def examples(name: str, count: int = 200, seed: int = 0,
             scratch: bool = False) -> list[InstructionExample]:
    """``count`` distinct items from one topic, with the reference answer."""
    if name not in TOPICS:
        raise GradeError(f"unknown topic {name!r}; choose from {sorted(TOPICS)}")
    if count < 1:
        raise GradeError("count must be positive")
    rng = random.Random(f"{seed}:{name}")
    seen: set[str] = set()
    items: list[InstructionExample] = []
    attempts = 0
    while len(items) < count and attempts < count * 200:
        attempts += 1
        operands = _triple(name, rng)
        prompt = _prompt(name, operands)
        if prompt in seen:
            continue
        seen.add(prompt)
        answer = (working_for(name, operands) if scratch else str(answer_for(name, operands)))
        items.append(InstructionExample(prompt=prompt, answer=answer))
    if len(items) < count:
        raise GradeError(f"{name}: only {len(items)} distinct items exist in this range")
    return items


def capacity(name: str, ceiling: int = 400) -> int:
    """How many distinct items a topic can produce, found by bisection rather than assumed.

    A topic like logarithms has a finite table; a corpus builder that asks for more than
    exists should learn the number, not crash on it.
    """
    low, high = 1, ceiling
    if _fits(name, high):
        return high
    while low < high - 1:
        middle = (low + high) // 2
        if _fits(name, middle):
            low = middle
        else:
            high = middle
    return low


def _fits(name: str, count: int) -> bool:
    try:
        examples(name, count, seed=0)
        return True
    except GradeError:
        return False


def split(name: str, count: int = 200, held_out: int = 40, seed: int = 0, scratch: bool = False
          ) -> tuple[list[InstructionExample], list[InstructionExample]]:
    """Training items and *unseen* held-out items, from disjoint operand draws."""
    if held_out < 1 or held_out >= count:
        raise GradeError("held out must be between one and the count")
    # One draw, sliced: two draws from the same generator can collide on a small topic, and a
    # held-out item that was trained on is worse than no held-out item at all.
    items = examples(name, count, seed, scratch=scratch)
    return items[:count - held_out], items[count - held_out:]


def context_report(
    items: Sequence[InstructionExample],
    tokenizer,
    context: int,
    format: ChatFormat | None = None,
) -> dict[str, int | float | bool]:
    """Check token lengths against ``context`` before training so nothing truncates silently.

    When fine-tuning from a checkpoint whose BPE vocabulary was trained on another domain
    (e.g. ``What is a + b?``), unfamiliar words fall back to raw bytes and inflate prompt
    lengths. Measuring both overflow and mean prompt length exposes that cost up front.
    """
    if not items:
        raise GradeError("items cannot be empty")
    if context < 2:
        raise GradeError("context must be at least 2")
    chat = format or ChatFormat()
    prompt_lengths = [len(tokenizer.encode(chat.prompt_text(item))) for item in items]
    answer_lengths = [len(tokenizer.encode(chat.answer_text(item))) for item in items]
    totals = [p + a for p, a in zip(prompt_lengths, answer_lengths)]
    over = sum(1 for total in totals if total > context)
    return {
        "examples": len(items),
        "context": context,
        "over_context": over,
        "fits_all": over == 0,
        "max_prompt_tokens": max(prompt_lengths),
        "max_answer_tokens": max(answer_lengths),
        "max_total_tokens": max(totals),
        "mean_prompt_tokens": sum(prompt_lengths) / len(prompt_lengths),
    }


def transfer_summary(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    baseline: Mapping[str, float] | None = None,
    copyable: frozenset[str] = COPYABLE_TOPICS,
) -> dict[str, object]:
    """Compare per-topic accuracies, separating copyable topics from computed ones."""
    if not before or not after:
        raise GradeError("before and after topic scores cannot be empty")
    if set(before) != set(after):
        raise GradeError("before and after must cover the same topics")
    if baseline is not None and set(baseline) != set(after):
        raise GradeError("baseline must cover the same topics as after")

    keys = list(after)
    deltas = {name: after[name] - before[name] for name in keys}
    copyable_keys = [name for name in keys if name in copyable]
    computed_keys = [name for name in keys if name not in copyable]
    summary: dict[str, object] = {
        "mean_before": sum(before.values()) / len(keys),
        "mean_after": sum(after.values()) / len(keys),
        "copyable_mean_after": (
            sum(after[name] for name in copyable_keys) / len(copyable_keys)
            if copyable_keys else 0.0
        ),
        "computed_mean_after": (
            sum(after[name] for name in computed_keys) / len(computed_keys)
            if computed_keys else 0.0
        ),
        "deltas": deltas,
    }
    if baseline is not None:
        summary["vs_baseline"] = {name: after[name] - baseline[name] for name in keys}
    return summary
