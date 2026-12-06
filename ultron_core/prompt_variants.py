"""The same question, asked four ways.

Every accuracy figure in this repository was produced with one rendering of the user turn.
An 830k-parameter model trained for ten thousand steps on that rendering may have learned the
string as much as the sum, so the honest version of "the model can add" is "the model adds
when asked this way" unless the rewording is measured.

The four arms vary the user turn and nothing else: the answer format, the exact-match rule
and the decoder stay fixed, so a difference between arms is about the prompt.
"""

from __future__ import annotations

import re
from typing import Sequence

__all__ = ["PromptError", "operands", "variants", "ARMS"]

#: The order arms are reported in. The control first, because a table that does not start
#: with the number it is meant to reproduce is a table with no anchor.
ARMS = ("control", "reworded", "decorated", "compressed")

_NUMBER = re.compile(r"-?\d+")


class PromptError(ValueError):
    """The question could not be read as an arithmetic problem."""


def operands(question: str) -> tuple[int, ...]:
    """The integers of a question, in order.

    Shared with the harness so an arm cannot drift onto a different question: the reworded
    prompt is generated from the same operands the original was.
    """
    values = tuple(int(match.group()) for match in _NUMBER.finditer(question))
    if not values:
        raise PromptError(f"no operands in {question!r}")
    return values


def _reworded(values: Sequence[int]) -> str:
    if len(values) == 1:
        return f"What is {values[0]}?"
    if len(values) == 2:
        return f"Add {values[0]} and {values[1]}."
    listed = ", ".join(str(value) for value in values[:-1])
    return f"Add {listed}, and {values[-1]}."


def variants(question: str) -> dict[str, str]:
    """The four renderings of one question, keyed by arm name.

    ``control`` is the training template; ``reworded`` says the same thing in words an agent
    would use; ``decorated`` wraps the training wording in the politeness a real user adds;
    ``compressed`` is the bare expression, which is what a person types into a calculator.
    """
    values = operands(question)
    expression = " + ".join(str(value) for value in values)
    return {
        "control": question,
        "reworded": _reworded(values),
        "decorated": f"Please answer with just the number.\n{question}",
        "compressed": f"{expression} =",
    }
