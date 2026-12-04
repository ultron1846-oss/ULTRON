"""Arithmetic traces a checker can replay, and a checker that does.

A transformer of fixed depth is a circuit of fixed depth. Multiplying two n-digit
numbers needs work proportional to n, so a model that must emit the answer in one
step is being asked to do something its architecture cannot do at any parameter
count: it can memorise a region of the input space and nothing more. The escape is
to make the model emit the *procedure* - one token per piece of work - so each
emitted token buys a fresh forward pass and the effective depth grows with the
number of tokens.

That only helps if the procedure is real. ULTRON's existing arithmetic examples
say "Compute 248 + 319." and then "Result = 567.", which restates the answer
rather than showing it: the model still computes in one step, and now has a second
chance to get it wrong. This module writes the trace a person actually writes -
one column at a time, with the carry in and the carry out both named - and then
*replays* it.

The trace grammar is fixed and machine-checkable:

    col 0: 8 + 9 + carry in 0 = 17, write 7 carry out 1
    col 1: 4 + 1 + carry in 1 = 6, write 6 carry out 0
    answer: 567

    col 0: 0 - 1 - borrow in 0 = -1, write 9 borrow out 1
    answer: 999

    partial 0: 248 * 9 = 2232
    partial 1: 248 * 3 = 744
    answer: 9672

Because both carries are named, :func:`replay` can check the arithmetic of every
column *without seeing the operands*: each column must satisfy
``x + y + carry_in == total`` and ``10 * carry_out + digit == total``, carries must
chain, and the digits must assemble to the stated answer. A trace that lies about
one digit or one carry is rejected. :func:`verify` adds what replay cannot know:
that the operands used in each column are the operands of the question, and that
the replayed result is the true one.

Nothing here runs a model or claims a capability. It produces honest targets, and
the machine that can refuse them.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

SUPPORTED_OPERATORS = ("+", "-", "*")

#: The validation status a record earns by being replayed and verified, as
#: opposed to "semantically_checked", which only asserts the final answer.
VALIDATION_STATUS = "trace_replayed"

_ADD = re.compile(
    r"^col (?P<index>\d+): (?P<x>\d+) \+ (?P<y>\d+) \+ carry in (?P<carry_in>\d+) "
    r"= (?P<total>\d+), write (?P<digit>\d+) carry out (?P<carry_out>\d+)$"
)
_SUB = re.compile(
    r"^col (?P<index>\d+): (?P<x>\d+) - (?P<y>\d+) - borrow in (?P<borrow_in>\d+) "
    r"= (?P<value>-?\d+), write (?P<digit>\d+) borrow out (?P<borrow_out>\d+)$"
)
_MUL = re.compile(
    r"^partial (?P<shift>\d+): (?P<a>\d+) \* (?P<digit>\d+) = (?P<product>\d+)$"
)
_ANSWER = re.compile(r"^answer: (?P<value>\d+)$")


class TraceError(ValueError):
    """Raised when a trace is malformed, inconsistent, or does not verify."""


def _digits(value: int) -> list[int]:
    """Digits of a non-negative integer, least significant first."""
    if value == 0:
        return [0]
    out: list[int] = []
    while value:
        out.append(value % 10)
        value //= 10
    return out


def _as_int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("operands must be integers")
    if value < 0:
        raise ValueError("column traces cover non-negative operands only")
    return value


def exact(operator: str, a: int, b: int) -> int:
    """The true result, computed independently of any trace."""
    _as_int(a), _as_int(b)
    if operator == "+":
        return a + b
    if operator == "-":
        if a < b:
            raise ValueError("subtraction traces require a >= b (no negative results)")
        return a - b
    if operator == "*":
        return a * b
    raise ValueError(f"unsupported operator {operator!r}")


# --------------------------------------------------------------------------- #
# writing traces
# --------------------------------------------------------------------------- #


def addition_steps(a: int, b: int) -> list[str]:
    """One line per column, least significant first, then the answer line."""
    _as_int(a), _as_int(b)
    left, right = _digits(a), _digits(b)
    columns = max(len(left), len(right))
    carry = 0
    lines: list[str] = []
    for column in range(columns):
        x = left[column] if column < len(left) else 0
        y = right[column] if column < len(right) else 0
        total = x + y + carry
        digit, carry_out = total % 10, total // 10
        lines.append(
            f"col {column}: {x} + {y} + carry in {carry} = {total}, "
            f"write {digit} carry out {carry_out}"
        )
        carry = carry_out
    if carry:
        # A final carry is its own column with no operand digits.
        lines.append(
            f"col {columns}: 0 + 0 + carry in {carry} = {carry}, "
            f"write {carry} carry out 0"
        )
    lines.append(f"answer: {a + b}")
    return lines


def subtraction_steps(a: int, b: int) -> list[str]:
    """Column subtraction with explicit borrows; requires ``a >= b``."""
    _as_int(a), _as_int(b)
    if a < b:
        raise ValueError("subtraction traces require a >= b (no negative results)")
    left, right = _digits(a), _digits(b)
    borrow = 0
    lines: list[str] = []
    for column in range(len(left)):
        x = left[column]
        y = right[column] if column < len(right) else 0
        value = x - y - borrow
        borrow_out = 1 if value < 0 else 0
        digit = value + 10 if value < 0 else value
        lines.append(
            f"col {column}: {x} - {y} - borrow in {borrow} = {value}, "
            f"write {digit} borrow out {borrow_out}"
        )
        borrow = borrow_out
    if borrow:
        raise AssertionError("a >= b cannot end with an outstanding borrow")
    lines.append(f"answer: {a - b}")
    return lines


def multiplication_steps(a: int, b: int) -> list[str]:
    """One partial product per digit of ``b``, then the stated total."""
    _as_int(a), _as_int(b)
    lines: list[str] = []
    for shift, digit in enumerate(_digits(b)):
        lines.append(f"partial {shift}: {a} * {digit} = {a * digit}")
    lines.append(f"answer: {a * b}")
    return lines


_WRITERS = {
    "+": addition_steps,
    "-": subtraction_steps,
    "*": multiplication_steps,
}


def trace(operator: str, a: int, b: int) -> list[str]:
    """Return the trace lines for ``a <operator> b``, answer line last."""
    writer = _WRITERS.get(operator)
    if writer is None:
        raise ValueError(f"unsupported operator {operator!r}")
    return writer(a, b)


# --------------------------------------------------------------------------- #
# replaying traces
# --------------------------------------------------------------------------- #


def _answer_line(lines: list[str]) -> int:
    for line in reversed(lines):
        match = _ANSWER.fullmatch(line.strip())
        if match:
            return int(match.group("value"))
    raise TraceError("trace has no well-formed answer line")


def _assemble(written: list[int]) -> int:
    total = 0
    for place, digit in enumerate(written):
        total += digit * (10 ** place)
    return total


def replay(operator: str, lines) -> int:
    """Check a trace's internal arithmetic and rebuild its answer.

    The operands are never consulted: every claim the trace makes is checked
    against the other claims in the same trace. That is what makes this a check
    of the trace rather than a recomputation that ignores it.
    """
    if operator not in _WRITERS:
        raise ValueError(f"unsupported operator {operator!r}")
    if isinstance(lines, (str, bytes)):
        raise TypeError("trace must be a sequence of lines, not a single string")
    if not isinstance(lines, (list, tuple)):
        raise TypeError("trace must be a sequence of lines")
    if not lines:
        raise TraceError("trace is empty")
    lines = [str(line) for line in lines]
    stated = _answer_line(lines)

    if operator in ("+", "-"):
        pattern = _ADD if operator == "+" else _SUB
        written: list[int] = []
        expected_index = 0
        pending = 0
        for line in lines:
            text = line.strip()
            if not text.startswith("col "):
                continue
            match = pattern.fullmatch(text)
            if match is None:
                raise TraceError(f"column line does not match the trace grammar: {text!r}")
            fields = {key: int(value) for key, value in match.groupdict().items()}
            if fields["index"] != expected_index:
                raise TraceError(
                    f"column {fields['index']} out of order, expected {expected_index}"
                )
            if operator == "+":
                if fields["carry_in"] != pending:
                    raise TraceError(
                        f"column {fields['index']} receives carry {fields['carry_in']}, "
                        f"but the previous column carried {pending}"
                    )
                if fields["x"] + fields["y"] + fields["carry_in"] != fields["total"]:
                    raise TraceError(f"column {fields['index']} sum is wrong: {text!r}")
                if 10 * fields["carry_out"] + fields["digit"] != fields["total"]:
                    raise TraceError(f"column {fields['index']} digit/carry disagree: {text!r}")
                pending = fields["carry_out"]
            else:
                if fields["borrow_in"] != pending:
                    raise TraceError(
                        f"column {fields['index']} receives borrow {fields['borrow_in']}, "
                        f"but the previous column borrowed {pending}"
                    )
                if fields["x"] - fields["y"] - fields["borrow_in"] != fields["value"]:
                    raise TraceError(f"column {fields['index']} difference is wrong: {text!r}")
                if fields["value"] + 10 * fields["borrow_out"] != fields["digit"]:
                    raise TraceError(f"column {fields['index']} digit/borrow disagree: {text!r}")
                pending = fields["borrow_out"]
            written.append(fields["digit"])
            expected_index += 1
        if not written:
            raise TraceError("trace contains no column lines")
        if operator == "+" and pending:
            raise TraceError("trace ends with an unwritten carry")
        assembled = _assemble(written)
    else:
        partials: list[tuple[int, int]] = []
        expected_shift = 0
        for line in lines:
            text = line.strip()
            if not text.startswith("partial "):
                continue
            match = _MUL.fullmatch(text)
            if match is None:
                raise TraceError(f"partial line does not match the trace grammar: {text!r}")
            fields = {key: int(value) for key, value in match.groupdict().items()}
            if fields["shift"] != expected_shift:
                raise TraceError(
                    f"partial {fields['shift']} out of order, expected {expected_shift}"
                )
            if fields["a"] * fields["digit"] != fields["product"]:
                raise TraceError(f"partial {fields['shift']} product is wrong: {text!r}")
            partials.append((fields["product"], fields["shift"]))
            expected_shift += 1
        if not partials:
            raise TraceError("trace contains no partial-product lines")
        assembled = sum(product * (10 ** shift) for product, shift in partials)

    if assembled != stated:
        raise TraceError(f"trace assembles to {assembled} but states answer {stated}")
    return assembled


def verify(operator: str, a: int, b: int, lines) -> int:
    """Replay the trace, then hold it against the operands and the true result."""
    replayed = replay(operator, lines)
    truth = exact(operator, a, b)
    if replayed != truth:
        raise TraceError(f"trace replays to {replayed}, but {a} {operator} {b} is {truth}")

    if operator in ("+", "-"):
        left, right = _digits(a), _digits(b)
        pattern = _ADD if operator == "+" else _SUB
        for line in lines:
            text = line.strip()
            match = pattern.fullmatch(text)
            if match is None:
                continue
            fields = {key: int(value) for key, value in match.groupdict().items()}
            index = fields["index"]
            expected_x = left[index] if index < len(left) else 0
            expected_y = right[index] if index < len(right) else 0
            if fields["x"] != expected_x:
                raise TraceError(
                    f"column {index} uses {fields['x']} where {a} has {expected_x}: {text!r}"
                )
            if fields["y"] != expected_y:
                raise TraceError(
                    f"column {index} uses {fields['y']} where {b} has {expected_y}: {text!r}"
                )
    else:
        multiplier_digits = _digits(b)
        for line in lines:
            match = _MUL.fullmatch(line.strip())
            if match is None:
                continue
            fields = {key: int(value) for key, value in match.groupdict().items()}
            shift = fields["shift"]
            expected_digit = multiplier_digits[shift] if shift < len(multiplier_digits) else None
            if expected_digit is None:
                raise TraceError(f"partial {shift} has no corresponding digit in {b}")
            if fields["digit"] != expected_digit:
                raise TraceError(
                    f"partial {shift} multiplies by {fields['digit']}, "
                    f"but digit {shift} of {b} is {expected_digit}"
                )
            if fields["a"] != a:
                raise TraceError(f"partial {shift} multiplies {fields['a']} instead of {a}")
    return replayed


@dataclass(frozen=True)
class ColumnRecord:
    """A verified trace in the shape the dataset writers already speak."""

    input_text: str
    target_text: str
    exact_answer: str
    operator: str
    a: int
    b: int
    topic: str = "column_arithmetic"

    def to_dict(self) -> dict:
        return {
            "input_text": self.input_text,
            "target_text": self.target_text,
            "exact_answer": self.exact_answer,
            "topic": self.topic,
            "generation_parameters": {"a": self.a, "b": self.b, "operator": self.operator},
            "validation_status": VALIDATION_STATUS,
            "provenance": (
                "ultron_core.column_arithmetic; replay() checked every column's "
                "arithmetic and rebuilt the answer from the emitted digits, then "
                "verify() compared it with exact()"
            ),
        }


def record(operator: str, a: int, b: int) -> ColumnRecord:
    """Build one training record whose target is the trace, already verified."""
    lines = trace(operator, a, b)
    verify(operator, a, b, lines)
    return ColumnRecord(
        input_text=f"{a} {operator} {b}",
        target_text="\n".join(lines),
        exact_answer=str(exact(operator, a, b)),
        operator=operator,
        a=a,
        b=b,
    )
