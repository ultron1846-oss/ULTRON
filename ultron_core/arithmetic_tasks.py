"""The arithmetic tasks Ultron is trained on and scored against.

Keeping the question sets in one place is what makes the measurements comparable:
every evaluation, every fine-tuning run and every test-time experiment draws from
the same definitions, so "accuracy on two-digit sums" means one thing.

Each task is a set of operand tuples. The prompt asks for the sum and the answer is
its decimal value, so the ground truth is computed, never tabulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .sft import InstructionExample

__all__ = [
    "ArithmeticTask",
    "TaskError",
    "TASKS",
    "addition_prompt",
    "examples",
    "split",
    "split_tasks",
    "union_examples",
]


class TaskError(ValueError):
    """An unknown task name, or a split that cannot be made."""


@dataclass(frozen=True)
class ArithmeticTask:
    """One arithmetic capability, defined by the operands it allows."""

    name: str
    operands: tuple[tuple[int, ...], ...]
    description: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise TaskError("a task needs a name")
        if not self.operands:
            raise TaskError(f"task {self.name!r} has no operands")
        for operand in self.operands:
            if len(operand) < 2:
                raise TaskError(f"task {self.name!r} has an operand tuple of one value")

    def __len__(self) -> int:
        return len(self.operands)

    def prompts(self) -> list[str]:
        return [addition_prompt(operand) for operand in self.operands]

    def examples(self) -> list[InstructionExample]:
        return [InstructionExample(addition_prompt(operand), str(sum(operand)))
                for operand in self.operands]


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


TASKS: dict[str, ArithmeticTask] = {
    "single": ArithmeticTask("single", _operands(terms=2, limit=10),
                             "two single-digit terms"),
    "double": ArithmeticTask("double", _operands(terms=2, limit=100),
                             "two two-digit terms"),
    "no-carry": ArithmeticTask("no-carry", _no_carry_operands(),
                               "two two-digit terms whose units digits do not carry"),
    "triple": ArithmeticTask("triple", _operands(terms=3, limit=10),
                             "three single-digit terms"),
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
