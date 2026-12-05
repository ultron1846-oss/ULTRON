"""The arithmetic tasks Ultron is trained on and scored against.

Keeping the question sets in one place is what makes the measurements comparable:
every evaluation, every fine-tuning run and every test-time experiment draws from
the same definitions, so "accuracy on two-digit sums" means one thing.

Each task is a set of operand tuples. The prompt asks for the sum and the answer is
its decimal value, so the ground truth is computed, never tabulated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .sft import InstructionExample

__all__ = [
    "ArithmeticTask",
    "TaskError",
    "TASKS",
    "addition_prompt",
    "carry_working",
    "examples",
    "split",
    "split_tasks",
    "union_examples",
    "final_integer",
]


class TaskError(ValueError):
    """An unknown task name, or a split that cannot be made."""


@dataclass(frozen=True)
class ArithmeticTask:
    """One arithmetic capability, defined by the operands it allows."""

    name: str
    operands: tuple[tuple[int, ...], ...]
    description: str
    #: How the question is asked: a sum of the operands, or a product of two sums.
    prompt_style: str = "sum"
    #: How the answer is written: just the value, or the working then the value.
    answer_style: str = "value"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise TaskError("a task needs a name")
        if not self.operands:
            raise TaskError(f"task {self.name!r} has no operands")
        if self.prompt_style not in ("sum", "two_step"):
            raise TaskError(f"unknown prompt style {self.prompt_style!r}")
        if self.answer_style not in ("value", "scratchpad", "carry"):
            raise TaskError(f"unknown answer style {self.answer_style!r}")
        expected = 4 if self.prompt_style == "two_step" else 2
        for operand in self.operands:
            if len(operand) < expected:
                raise TaskError(
                    f"task {self.name!r} needs operands of {expected} values, got {len(operand)}")

    def __len__(self) -> int:
        return len(self.operands)

    def prompts(self) -> list[str]:
        return [self.question(operand) for operand in self.operands]

    def question(self, operands: tuple[int, ...]) -> str:
        if self.prompt_style == "two_step":
            left, right, third, fourth = operands
            return f"What is ({left} + {right}) * ({third} + {fourth})?"
        return addition_prompt(operands)

    def answer(self, operands: tuple[int, ...]) -> str:
        if self.answer_style == "carry":
            if len(operands) != 2:
                raise TaskError(f"carry working needs two operands, got {len(operands)}")
            return carry_working(operands[0], operands[1])
        if self.prompt_style == "two_step":
            left, right, third, fourth = operands
            first, second = left + right, third + fourth
            total = first * second
            if self.answer_style == "scratchpad":
                return (f"{left}+{right}={first}; {third}+{fourth}={second}; "
                        f"{first}*{second}={total}; {total}")
            return str(total)
        return str(sum(operands))

    def examples(self) -> list[InstructionExample]:
        return [InstructionExample(self.question(operand), self.answer(operand))
                for operand in self.operands]


def carry_working(left: int, right: int) -> str:
    """The column-by-column working for a two-digit addition, carry included.

    Written so the second line cannot be completed without the first: the tens column is
    ``4+8+1=13`` only if the units column produced a carry. A transcript that guesses the
    result without computing the carry gets the middle number wrong.
    """
    if not (0 <= left < 100 and 0 <= right < 100):
        raise TaskError(f"carry working is defined for two-digit operands, got {left}, {right}")
    units = left % 10 + right % 10
    carry = units // 10
    tens = left // 10 + right // 10 + carry
    first = f"{left % 10}+{right % 10}={units}"
    if carry:
        first += f" c{carry}"
    second = f"{left // 10}+{right // 10}" + (f"+{carry}" if carry else "") + f"={tens}"
    return f"{first}; {second}; {left + right}"


def addition_prompt(operands: Sequence[int]) -> str:
    """The question text for one set of operands."""
    expression = " + ".join(str(value) for value in operands)
    return f"What is {expression}?"


def _operands(*, terms: int, limit: int) -> tuple[tuple[int, ...], ...]:
    """Every ordered tuple of `terms` values below `limit`."""
    tuples: list[tuple[int, ...]] = [()]
    for _ in range(terms):
        tuples = [prefix + (value,) for prefix in tuples for value in range(limit)]
    return tuple(tuples)


def _no_carry_operands() -> tuple[tuple[int, ...], ...]:
    """Two-digit sums whose units digits never carry.

    A stepping stone: the model can add the columns independently, so the task is
    learnable before the harder one is attempted.
    """
    return tuple((left, right)
                 for left in range(100) for right in range(100)
                 if left % 10 + right % 10 < 10)


def _carry_operands() -> tuple[tuple[int, ...], ...]:
    """Two-digit sums whose units column carries into the tens column."""
    return tuple((left, right)
                 for left in range(10, 100) for right in range(10, 100)
                 if left % 10 + right % 10 >= 10)


TASKS: dict[str, ArithmeticTask] = {
    "single": ArithmeticTask("single", _operands(terms=2, limit=10),
                             "two single-digit terms"),
    "double": ArithmeticTask("double", _operands(terms=2, limit=100),
                             "two two-digit terms"),
    "no-carry": ArithmeticTask("no-carry", _no_carry_operands(),
                               "two two-digit terms whose units digits do not carry"),
    "triple": ArithmeticTask("triple", _operands(terms=3, limit=10),
                             "three single-digit terms"),
    "carry": ArithmeticTask("carry", _carry_operands(),
                            "two two-digit terms whose units digits carry"),
    "carry-scratch": ArithmeticTask("carry-scratch", _carry_operands(),
                                    "two two-digit carries, working written column by column",
                                    answer_style="carry"),
    "two-step": ArithmeticTask("two-step", _operands(terms=4, limit=10),
                               "two sums, multiplied", prompt_style="two_step"),
    "two-step-scratch": ArithmeticTask("two-step-scratch", _operands(terms=4, limit=10),
                                       "two sums, multiplied, with the working shown",
                                       prompt_style="two_step", answer_style="scratchpad"),
}


def examples(name: str) -> list[InstructionExample]:
    """Every instruction example for one task."""
    if name not in TASKS:
        raise TaskError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name].examples()


def split(items: Iterable[InstructionExample], held_out: int, seed: int) -> tuple[
        list[InstructionExample], list[InstructionExample]]:
    """Split by example, so a held-out question is a question never trained on.

    Returns ``(train, validation)``. The split is deterministic for a seed, the two
    halves are disjoint, and together they are the input - so a benchmark cannot
    accidentally score a pair the model memorised, nor silently drop one.
    """
    items = list(items)
    if held_out < 0:
        raise TaskError("held_out cannot be negative")
    if held_out >= len(items):
        raise TaskError(f"cannot hold out {held_out} of {len(items)} examples")
    order = _permutation(len(items), seed)
    chosen = set(order[:held_out])
    train = [item for index, item in enumerate(items) if index not in chosen]
    validation = [items[index] for index in sorted(chosen)]
    return train, validation


def final_integer(text: str) -> str:
    """The last integer written in a piece of working, or an empty string.

    A scratchpad answer ends in its result, so the last number is the answer. Scoring
    on it separates "worked the problem correctly" from "wrote the taught text
    exactly", which is the point of teaching intermediate steps at all.
    """
    if not isinstance(text, str):
        raise TaskError("text must be a string")
    numbers = re.findall(r"-?\d+", text)
    return numbers[-1] if numbers else ""


def union_examples(names: Sequence[str]) -> list[InstructionExample]:
    """Every example from several tasks, deduplicated by prompt.

    The tasks overlap: "What is 2 + 3?" is both a single-digit sum and a two-digit
    one. Training on the raw concatenation would weight such questions twice, so
    the union keeps the first occurrence.
    """
    if not names:
        raise TaskError("at least one task is required")
    seen: dict[str, InstructionExample] = {}
    ordered: list[InstructionExample] = []
    for name in names:
        for item in examples(name):
            if item.prompt not in seen:
                seen[item.prompt] = item
                ordered.append(item)
    return ordered


def split_tasks(names: Sequence[str], held_out_per_task: int, seed: int) -> tuple[
        list[InstructionExample], dict[str, list[InstructionExample]]]:
    """Split several tasks together, holding questions out by prompt across all of them.

    Returns ``(train, validation_by_task)``. A question is either trained on or withheld
    everywhere it appears: because a single-digit sum is also a two-digit sum, holding
    one out for the small task must remove it from the large task's training set, or the
    "held out" score would be a memory test.
    """
    if not names:
        raise TaskError("at least one task is required")
    held: dict[str, InstructionExample] = {}
    for offset, name in enumerate(names):
        items = examples(name)
        if held_out_per_task < 0:
            raise TaskError("held_out cannot be negative")
        if held_out_per_task >= len(items):
            raise TaskError(f"cannot hold out {held_out_per_task} of {len(items)} {name}")
        order = _permutation(len(items), seed + offset)
        for index in order[:held_out_per_task]:
            item = items[index]
            held.setdefault(item.prompt, item)

    validation: dict[str, list[InstructionExample]] = {}
    for name in names:
        prompts = {item.prompt for item in examples(name)} & set(held)
        validation[name] = [held[prompt] for prompt in sorted(prompts)]
    train = [item for item in union_examples(names) if item.prompt not in held]
    if {item.prompt for item in train} & set(held):
        raise TaskError("a withheld question survived into the training set")
    return train, validation


def _permutation(size: int, seed: int) -> list[int]:
    """A deterministic permutation without importing torch.

    Hashing each index with the seed and sorting is enough here and keeps this
    module importable where torch is not installed.
    """
    import random

    order = list(range(size))
    random.Random(seed).shuffle(order)
    return order
