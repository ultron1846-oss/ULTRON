"""Compressed principles: the rules that generate the answers, not the answers.

A corpus of 27,723 question/answer pairs teaches a model what to say. It does not
teach it *why* - "25 + 25 is 50" is one fact, "addition aligns place values and
carries one for every ten" is every fact of its kind. This module keeps the second
thing: a small set of **methods**, each of which reproduces the answers of a whole
family of rows by the rule a textbook would state.

The honesty rules are the same as everywhere else in this repository:

- A method is **independent of the checker** that verified the rows. Where the
  point of the concept is the arithmetic, the method does not use the arithmetic
  shortcut: addition is a column loop with carries, multiplication is partial
  products, division is repeated subtraction, gcd is Euclid, and so on. The only
  operations it is allowed to take for granted are the ones a child is taught
  first - adding two single digits, multiplying two single digits.
- Every concept is **replayed against the corpus** before it is written. A single
  counterexample aborts the build; a concept that cannot reproduce its rows is not
  a concept, it is a caption.
- The prose here is **authored locally** and original. No textbook text is copied,
  because no reachable textbook cleared the licence gate (see
  `docs/FREE_MATH_DATA_SOURCES.md`).

Run it::

    python3 -m ultron_core.principles --rows data/external/deepmind.jsonl \\
        --out data/principles/principles.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:  # pragma: no cover - import shim
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ultron_core import axioms  # noqa: E402

TOOL_VERSION = "1.0.0"
DEFAULT_ROWS = "data/external/deepmind.jsonl"
DEFAULT_OUT = "data/principles/principles.jsonl"
MAX_STEPS = 12


class ConceptError(RuntimeError):
    """A concept could not be demonstrated, so it is not written."""


# --------------------------------------------------------------------------- #
# single-digit arithmetic: the only facts these methods are allowed to assume
# --------------------------------------------------------------------------- #

# Every method below works on lists of digits, least significant first. The
# arithmetic it uses on those digits is the multiplication table and the addition
# table - 7 + 5 = 12, 8 * 6 = 48 - because that is where teaching starts.

def _magnitude_digits(value: int) -> list[int]:
    """``7048`` -> ``[8, 4, 0, 7]`` (least significant first)."""
    if value < 0:
        raise ConceptError("magnitude expected, got a signed integer")
    if value == 0:
        return [0]
    digits: list[int] = []
    while value:
        digits.append(value % 10)
        value //= 10
    return digits


def _digits_value(digits: list[int]) -> int:
    total = 0
    for digit in reversed(digits):
        total = total * 10 + digit
    return total


def _line_up(left: list[int], right: list[int]) -> tuple[list[int], list[int]]:
    """Pad the shorter number with leading zeros so the columns line up."""
    width = max(len(left), len(right))
    return (left + [0] * (width - len(left)), right + [0] * (width - len(right)))


def _add_magnitudes(left: int, right: int, base: int = 10) -> int:
    """Column addition with carries: 1 is carried for every ``base`` in a column."""
    left_digits, right_digits = _line_up(_magnitude_digits(left), _magnitude_digits(right))
    carried = 0
    columns: list[int] = []
    for index in range(len(left_digits)):
        column = left_digits[index] + right_digits[index] + carried
        columns.append(column % base)
        carried = column // base
    if carried:
        columns.append(carried)
    return _digits_value(columns)


def _subtract_magnitudes(left: int, right: int, base: int = 10) -> int:
    """Column subtraction with borrowing, for ``left >= right``."""
    if left < right:
        raise ConceptError("borrowing subtraction needs the larger number first")
    left_digits, right_digits = _line_up(_magnitude_digits(left), _magnitude_digits(right))
    borrowed = 0
    columns: list[int] = []
    for index in range(len(left_digits)):
        column = left_digits[index] - borrowed - right_digits[index]
        if column < 0:
            column += base
            borrowed = 1
        else:
            borrowed = 0
        columns.append(column)
    if borrowed:
        raise ConceptError("borrowing ran out of columns")
    return _digits_value(columns)


def _add_signed(left: int, right: int, base: int = 10) -> int:
    """Signed addition, reduced to the two magnitude routines above."""
    if left >= 0 and right >= 0:
        return _add_magnitudes(left, right, base)
    if left < 0 and right < 0:
        return -_add_magnitudes(-left, -right, base)
    positives, negatives = (left, -right) if left >= 0 else (right, -left)
    if positives >= negatives:
        return _subtract_magnitudes(positives, negatives, base)
    return -_subtract_magnitudes(negatives, positives, base)


def _signed_multiply(left: int, right: int) -> int:
    """Signed multiplication: multiply the magnitudes, then fix the sign."""
    product = _multiply_magnitudes(abs(left), abs(right))
    return -product if (left < 0) != (right < 0) else product


def _multiply_magnitudes(left: int, right: int) -> int:
    """Partial products: multiply by one digit, shift, then add the rows up."""
    left_digits = _magnitude_digits(left)
    right_digits = _magnitude_digits(right)
    total = 0
    for shift, multiplier_digit in enumerate(right_digits):
        row: list[int] = [0] * shift
        carried = 0
        for digit in left_digits:
            column = digit * multiplier_digit + carried
            row.append(column % 10)
            carried = column // 10
        if carried:
            row.append(carried)
        total = _add_magnitudes(total, _digits_value(row))
    return total


def _divide_magnitudes(dividend: int, divisor: int) -> tuple[int, int]:
    """Long division: bring a digit down, subtract the divisor until it no longer fits.

    Returns ``(quotient, remainder)``. Each quotient digit is literally the number
    of times the divisor was subtracted in that column.
    """
    if divisor == 0:
        raise ConceptError("division by zero has no quotient")
    quotient_digits: list[int] = []
    remainder = 0
    for digit in reversed(_magnitude_digits(dividend)):
        remainder = remainder * 10 + digit
        subtractions = 0
        while remainder >= divisor:
            remainder = _subtract_magnitudes(remainder, divisor)
            subtractions += 1
        quotient_digits.append(subtractions)
    return _digits_value(list(reversed(quotient_digits))), remainder


def _gcd(left: int, right: int) -> int:
    """Euclid: replace the pair by (divisor, remainder) until the remainder is zero."""
    left, right = abs(left), abs(right)
    while right:
        left, right = right, _division_step(left, right)
    return left


def _division_step(dividend: int, divisor: int) -> int:
    """The remainder of ``dividend / divisor``, as division defines it (no ``%``)."""
    return _divide_magnitudes(dividend, divisor)[1]


def _lcm(left: int, right: int) -> int:
    """``lcm(a, b) = a * b / gcd(a, b)``: the least common multiple is forced by the gcd."""
    if left == 0 or right == 0:
        return 0
    product = _multiply_magnitudes(abs(left), abs(right))
    return _divide_magnitudes(product, _gcd(left, right))[0]


def _trial_division(value: int) -> list[int]:
    """Prime factors: divide out the smallest prime that fits, again and again."""
    factors: list[int] = []
    remainder = value
    candidate = 2
    while _multiply_magnitudes(candidate, candidate) <= remainder:
        while _division_step(remainder, candidate) == 0:
            factors.append(candidate)
            remainder = _divide_magnitudes(remainder, candidate)[0]
        candidate = _add_signed(candidate, 1)
    if remainder > 1:
        factors.append(remainder)
    return factors


def _distinct(factors: list[int]) -> list[int]:
    seen: list[int] = []
    for factor in factors:
        if not seen or seen[-1] != factor:
            seen.append(factor)
    return seen


# --------------------------------------------------------------------------- #
# exact decimals: "align the points, then add the columns"
# --------------------------------------------------------------------------- #

_DECIMAL = re.compile(r"^-?\d+(?:\.\d+)?$")


def _decimal_parts(text: str) -> tuple[int, int]:
    """``-7037.5`` -> ``(-70375, 1)``: the value as a scaled integer, and the scale."""
    body = text.strip()
    if not _DECIMAL.match(body):
        raise ConceptError(f"{text!r} is not a decimal numeral")
    sign = -1 if body.startswith("-") else 1
    body = body.lstrip("-")
    whole, _, fraction = body.partition(".")
    scale = len(fraction)
    return sign * int(whole + fraction), scale


def _scale_to_common(parts: list[tuple[int, int]]) -> tuple[list[int], int]:
    scale = max(scale for _, scale in parts)
    scaled = [value * 10 ** (scale - own) for value, own in parts]
    return scaled, scale


def _render_scaled(value: int, scale: int) -> str:
    if scale == 0:
        return str(value)
    sign = "-" if value < 0 else ""
    digits = str(abs(value)).rjust(scale + 1, "0")
    whole, fraction = digits[:-scale], digits[-scale:]
    fraction = fraction.rstrip("0")
    return f"{sign}{whole}.{fraction}" if fraction else f"{sign}{whole}"


# --------------------------------------------------------------------------- #
# methods: question text in, (normalised answer, steps) out
# --------------------------------------------------------------------------- #


def _terms(text: str) -> list[str] | None:
    """Split ``-7048 + 4`` / ``0.5 - -57708`` / ``-0.5+56730`` into signed terms."""
    if "(" in text or ")" in text:
        return None
    compact = " ".join(text.split())
    if not compact:
        return None
    # "+ -" is a minus written twice; "- -" is a plus. Tidy before reading the terms.
    while True:
        tidied = compact.replace("+ -", "- ").replace("- +", "- ").replace("- -", "+ ")
        if tidied == compact:
            break
        compact = tidied
    parts = re.findall(r"[+-]?\s*[0-9.]+", compact)
    if not parts:
        return None
    rejoined = "".join(part.replace(" ", "") for part in parts)
    if rejoined != compact.replace(" ", ""):
        return None
    return [part.replace(" ", "") for part in parts]


def _question_body(question: str) -> str | None:
    """Strip the wording a question wraps its expression in; a bare expression is a question."""
    text = " ".join(question.split()).rstrip("?.")
    lowered = text.lower()
    for prefix in ("what is the value of ", "what is ", "calculate ", "compute "):
        if lowered.startswith(prefix):
            return text[len(prefix):].strip()
    return text.strip() or None


def method_add_sub(question: str) -> tuple[str, list[str]] | None:
    """``What is -7048 + 4?`` by column addition and borrowing."""
    body = _question_body(question)
    if body is None:
        return None
    terms = _terms(body)
    if terms is None or len(terms) < 2:
        return None
    parts = [_decimal_parts(term.lstrip("+")) for term in terms]
    scaled, scale = _scale_to_common(parts)
    total = scaled[0]
    for value in scaled[1:]:
        total = _add_signed(total, value)
    answer = _render_scaled(total, scale)
    steps = _column_steps([_render_scaled(value, scale) for value in scaled], answer,
                          "align on the units digit, then work column by column")
    if any(value < 0 for value in scaled[1:]):
        steps.append(f"a column that would go below zero borrows one from its left "
                     f"neighbour: the answer is {answer}")
    else:
        steps.append(f"carry one for every ten the column reaches: the answer is {answer}")
    return answer, steps[:MAX_STEPS]


def _column_steps(operands: list[str], result: str, heading: str) -> list[str]:
    """Render the numbers right-aligned, the way a page of arithmetic looks."""
    width = max([len(result)] + [len(operand) for operand in operands])
    lines = [heading]
    lines += [operand.rjust(width) for operand in operands]
    lines.append("-" * width)
    lines.append(result.rjust(width))
    return lines


_MULTIPLY = re.compile(r"^([+-]?[0-9.]+)\s*\*\s*([+-]?[0-9.]+)$")


def method_multiply(question: str) -> tuple[str, list[str]] | None:
    """``Calculate 2*518.796.`` by partial products."""
    body = _question_body(question)
    if body is None:
        return None
    match = _MULTIPLY.match(body.strip())
    if not match:
        return None
    left_value, left_scale = _decimal_parts(match.group(1))
    right_value, right_scale = _decimal_parts(match.group(2))
    left_magnitude, right_magnitude = abs(left_value), abs(right_value)
    total = 0
    steps = [f"ignore the decimal points for now: {left_magnitude} * {right_magnitude}"]
    for shift, digit in enumerate(_magnitude_digits(right_magnitude)):
        partial = _multiply_magnitudes(left_magnitude, digit)
        shifted = _digits_value([0] * shift + _magnitude_digits(partial))
        total = _add_magnitudes(total, shifted)
        steps.append(f"{left_magnitude} * {digit} = {partial}, shifted {shift} place(s) "
                     f"left for the {['units', 'tens', 'hundreds', 'thousands', 'ten thousands'][min(shift, 4)]}")
    steps.append(f"add the partial products: {total}")
    if left_scale + right_scale:
        steps.append(f"the factors had {left_scale + right_scale} decimal place(s) between them, "
                     f"so the product has that many")
    sign = -1 if (left_value < 0) != (right_value < 0) else 1
    scale = left_scale + right_scale
    if sign < 0:
        steps.append("one factor was negative, so the product is negative")
    return _render_scaled(sign * total, scale), steps[:MAX_STEPS]


_DIVIDE = re.compile(r"^divide\s+(-?[0-9]+)\s+by\s+(-?[0-9]+)$", re.IGNORECASE)


def method_divide(question: str) -> tuple[str, list[str]] | None:
    """``Divide 3175 by -635.`` by long division, then reduce the fraction."""
    match = _DIVIDE.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    dividend, divisor = int(match.group(1)), int(match.group(2))
    if divisor == 0:
        raise ConceptError("division by zero has no quotient")
    quotient, remainder = _divide_magnitudes(abs(dividend), abs(divisor))
    sign = -1 if (dividend < 0) != (divisor < 0) else 1
    if remainder == 0:
        return str(sign * quotient), [
            f"subtract {abs(divisor)} from {abs(dividend)} {quotient} times with nothing left over",
            "the remainder is zero, so the quotient is exact",
        ]
    divisor_magnitude = abs(divisor)
    common = _gcd(remainder, divisor_magnitude)
    numerator = _divide_magnitudes(remainder, common)[0]
    denominator = _divide_magnitudes(divisor_magnitude, common)[0]
    whole = _multiply_magnitudes(quotient, denominator)
    numerator = _add_signed(numerator, whole)
    steps = [
        f"{abs(dividend)} = {quotient} * {divisor_magnitude} + {remainder}",
        f"a remainder of {remainder} over {divisor_magnitude} is reduced by the "
        f"common factor {common}",
        "a fraction is in lowest terms when the gcd of numerator and denominator is 1",
    ]
    return str(sign * numerator) + "/" + str(denominator), steps


_REMAINDER = re.compile(
    r"^calculate the remainder when\s+(-?\d+)\s+is divided by\s+(-?\d+)$", re.IGNORECASE)


def method_remainder(question: str) -> tuple[str, list[str]] | None:
    """The remainder is what is left after the divisor is subtracted as often as it fits."""
    match = _REMAINDER.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    dividend, divisor = int(match.group(1)), int(match.group(2))
    if divisor == 0:
        raise ConceptError("division by zero has no remainder")
    if dividend < 0 or divisor < 0:
        return None  # signed remainders are a convention, not a theorem: do not claim them
    quotient, remainder = _divide_magnitudes(dividend, divisor)
    return str(remainder), [
        f"{dividend} = {quotient} * {divisor} + {remainder}",
        "the remainder is always smaller than the divisor",
    ]


_GCD = re.compile(
    r"^calculate the (?:highest common factor|greatest common divisor) of\s+(\d+)\s+and\s+(\d+)$",
    re.IGNORECASE)


def method_gcd(question: str) -> tuple[str, list[str]] | None:
    """Euclid: replace the pair by (divisor, remainder) until the remainder is zero."""
    match = _GCD.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    left, right = int(match.group(1)), int(match.group(2))
    steps = []
    a, b = left, right
    while b:
        steps.append(f"{a} = {_divide_magnitudes(a, b)[0]} * {b} + {_divide_magnitudes(a, b)[1]}")
        a, b = b, _division_step(a, b)
    steps.append(f"the last non-zero remainder, {a}, divides both")
    return str(a), steps[:MAX_STEPS]


_LCM = re.compile(
    r"^calculate the (?:common denominator|least common multiple) of\s+(-?\d+)/(\d+)\s+and\s+"
    r"(-?\d+)/(\d+)$", re.IGNORECASE)


def method_lcm(question: str) -> tuple[str, list[str]] | None:
    """The common denominator of two fractions is the lcm of their denominators."""
    match = _LCM.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    first, second = int(match.group(2)), int(match.group(4))
    common = _gcd(first, second)
    least = _lcm(first, second)
    return str(least), [
        f"gcd({first}, {second}) = {common}",
        f"lcm = {first} * {second} / {common} = {least}",
        "the lcm is the smallest number both denominators divide",
    ]


_FACTORS = re.compile(
    r"^(?:what are|list|write down) the prime factors of\s+(\d+)$", re.IGNORECASE)


def method_prime_factors(question: str) -> tuple[str, list[str]] | None:
    """Trial division by the smallest prime that fits, repeated to exhaustion."""
    match = _FACTORS.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    value = int(match.group(1))
    factors = _trial_division(value)
    distinct = _distinct(factors)
    steps = [
        f"divide out the smallest prime that fits, again and again: {factors}",
        "each prime is listed once, however often it divides",
    ]
    return ", ".join(str(factor) for factor in distinct), steps


_PLACES = {
    "units": 0, "ones": 0, "tens": 1, "hundreds": 2, "thousands": 3, "ten thousands": 4,
    "hundred thousands": 5, "millions": 6, "ten millions": 7, "hundred millions": 8,
    "billions": 9, "ten billions": 10, "hundred billions": 11, "trillions": 12,
}

_PLACE_VALUE = re.compile(r"^what is the ([a-z ]+?) digit of\s+(-?\d+)$", re.IGNORECASE)


def method_place_value(question: str) -> tuple[str, list[str]] | None:
    """A numeral is a sum of digits, each worth ten times the digit on its right."""
    match = _PLACE_VALUE.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    place = match.group(1).strip().lower()
    if place not in _PLACES:
        raise ConceptError(f"unknown place name {place!r}")
    numeral = match.group(2).lstrip("-")
    position = _PLACES[place]
    digits = numeral[::-1]
    if position >= len(digits):
        return "0", [f"{numeral} has no {place} digit, so it is 0"]
    return digits[position], [
        f"write {numeral} right to left: units, tens, hundreds, ...",
        f"the {place} digit is the one {position} place(s) from the right",
    ]


_ROUND = re.compile(
    r"^(?:what is |round )?(-?[0-9.]+) (?:rounded )?to the nearest ([a-z ]+|\d+)$", re.IGNORECASE)
_ROUND_DECIMALS = re.compile(
    r"^(?:what is |round )?(-?[0-9.]+) (?:rounded )?to (\w+) (?:decimal places?|dps?)$",
    re.IGNORECASE)

_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _round_scaled(value: int, scale: int, keep: int) -> int:
    """Round the last ``scale - keep`` digits away, halves going up in magnitude."""
    if keep >= scale:
        return value * 10 ** (keep - scale)
    power = 10 ** (scale - keep)
    magnitude = abs(value)
    cut = magnitude // power
    rest = magnitude - cut * power
    if rest * 2 >= power:
        cut += 1
    return (cut if value >= 0 else -cut) * power


def method_rounding(question: str) -> tuple[str, list[str]] | None:
    """Look at the digit just past the cut: five or more rounds the last kept digit up."""
    text = " ".join(question.split()).rstrip("?.")
    decimals = _ROUND_DECIMALS.match(text)
    if decimals:
        value, scale = _decimal_parts(decimals.group(1))
        word = decimals.group(2).lower()
        places = int(word) if word.isdigit() else _WORDS.get(word)
        if places is None:
            raise ConceptError(f"unknown decimal count {decimals.group(2)!r}")
        rounded = _round_scaled(value, scale, places)
        return _render_scaled(rounded, scale), [
            f"keep {places} decimal place(s); the digit after them decides",
            "0-4 leaves the last kept digit alone, 5-9 raises it by one",
        ]
    nearest = _ROUND.match(text)
    if not nearest:
        return None
    value, scale = _decimal_parts(nearest.group(1))
    target = nearest.group(2).strip().lower()
    words = target.split()
    if words and words[0] == "one":
        words = words[1:]
    phrase = " ".join(words)
    if phrase.isdigit():
        step = int(phrase)
    elif phrase in ("integer", "whole number", "whole"):
        step = 1
    else:
        for candidate in (phrase, phrase + "s"):
            if candidate in _PLACES:
                step = 10 ** _PLACES[candidate]
                break
        else:
            raise ConceptError(f"unknown rounding target {target!r}")
    scaled_step = step * 10 ** scale
    magnitude = abs(value)
    cut = magnitude // scaled_step
    rest = magnitude - cut * scaled_step
    if rest * 2 >= scaled_step:
        cut += 1
    rounded = cut if value >= 0 else -cut
    return str(rounded * step), [
        f"the nearest {step} sits at a multiple of {step}",
        f"{abs(value) / 10 ** scale} is {rest}/{scaled_step} of the way to the next one",
    ]


_BASE_CONVERSION = re.compile(
    r"^(?:convert\s+)?(-?[0-9a-z]+)\s*\(base\s*(\d+)\)\s*(?:to|in)\s*base\s*(\d+)$",
    re.IGNORECASE)
_BASE_SUM = re.compile(
    r"^in base\s*(\d+),\s*what is\s+(-?[0-9a-z]+(?:\s*[-+]\s*-?[0-9a-z]+)*)$", re.IGNORECASE)

_BASE_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _from_base(numeral: str, base: int) -> int:
    """A numeral is a sum of digit * base^position: fold left, multiplying by the base."""
    total = 0
    for character in numeral.lower():
        total = total * base + _BASE_DIGITS.index(character)
    return total


def _to_base(value: int, base: int) -> str:
    """Read the remainder off repeatedly: each remainder is the next digit, right to left."""
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    digits: list[str] = []
    magnitude = abs(value)
    while magnitude:
        magnitude, remainder = divmod(magnitude, base)
        digits.append(_BASE_DIGITS[remainder])
    return sign + "".join(reversed(digits))


def method_base_conversion(question: str) -> tuple[str, list[str]] | None:
    """Positional notation in any base: expand, then collect remainders."""
    text = re.sub(r"^what is\s+", "", " ".join(question.split()).rstrip("?."), flags=re.IGNORECASE)
    match = _BASE_CONVERSION.match(text)
    if not match:
        return None
    numeral = match.group(1)
    source, target = int(match.group(2)), int(match.group(3))
    sign = -1 if numeral.startswith("-") else 1
    value = sign * _from_base(numeral.lstrip("-"), source)
    return _to_base(value, target), [
        f"read {numeral.lstrip('-')} in base {source} as a sum of digit * {source}^position",
        f"that is {value} in base 10",
        f"divide {abs(value)} by {target} and read the remainders right to left",
    ]


def _base_digits(value: int, base: int) -> list[int]:
    """Digits of ``value`` in ``base``, least significant first."""
    if value == 0:
        return [0]
    digits: list[int] = []
    while value:
        value, remainder = divmod(value, base)
        digits.append(remainder)
    return digits


def _base_value(digits: list[int], base: int) -> int:
    total = 0
    for digit in reversed(digits):
        total = total * base + digit
    return total


def _add_in_base(left: int, right: int, base: int) -> int:
    """Column addition in ``base``: one is carried for every ``base`` in a column."""
    left_digits, right_digits = _line_up(_base_digits(left, base), _base_digits(right, base))
    carried = 0
    columns: list[int] = []
    for index in range(len(left_digits)):
        column = left_digits[index] + right_digits[index] + carried
        columns.append(column % base)
        carried = column // base
    if carried:
        columns.append(carried)
    return _base_value(columns, base)


def _subtract_in_base(left: int, right: int, base: int) -> int:
    """Column subtraction in ``base``, borrowing one copy of ``base`` per column."""
    if left < right:
        raise ConceptError("borrowing subtraction needs the larger number first")
    left_digits, right_digits = _line_up(_base_digits(left, base), _base_digits(right, base))
    borrowed = 0
    columns: list[int] = []
    for index in range(len(left_digits)):
        column = left_digits[index] - borrowed - right_digits[index]
        if column < 0:
            column += base
            borrowed = 1
        else:
            borrowed = 0
        columns.append(column)
    if borrowed:
        raise ConceptError("borrowing ran out of columns")
    return _base_value(columns, base)


def _signed_add_in_base(left: int, right: int, base: int) -> int:
    if left >= 0 and right >= 0:
        return _add_in_base(left, right, base)
    if left < 0 and right < 0:
        return -_add_in_base(-left, -right, base)
    positives, negatives = (left, -right) if left >= 0 else (right, -left)
    if positives >= negatives:
        return _subtract_in_base(positives, negatives, base)
    return -_subtract_in_base(negatives, positives, base)


def method_base_arithmetic(question: str) -> tuple[str, list[str]] | None:
    """The same column algorithm, carrying one for every ``base`` instead of every ten."""
    match = _BASE_SUM.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    base = int(match.group(1))
    expression = match.group(2)
    while True:
        tidied = re.sub(r"\+\s*-", "- ", expression)
        tidied = re.sub(r"-\s*-", "+ ", tidied)
        if tidied == expression:
            break
        expression = tidied
    total = 0
    for sign, numeral in re.findall(r"([-+])?\s*([0-9a-z]+)", expression):
        value = _from_base(numeral, base)
        total = _signed_add_in_base(total, -value if sign == "-" else value, base)
    return _to_base(total, base), [
        f"work in base {base}: a column carries when it reaches {base}, not 10",
        f"the total is {total} in base 10",
        f"write it back in base {base}",
    ]


_SOLVE_LINEAR = re.compile(r"^solve (.+?) for ([a-z])$", re.IGNORECASE)


def _linear_terms(text: str, variable: str) -> tuple[int, int] | None:
    """``244*v`` -> (244, 0); ``-5150 + 514`` -> (0, -4636). Coefficients only, no solver."""
    if not text.strip():
        return None
    coefficient, constant = 0, 0
    for sign, term in re.findall(r"([+-]?)\s*([^+-]+)", text):
        term = term.strip()
        if not term:
            continue
        weight = -1 if sign == "-" else 1
        if variable in term:
            body = term.replace(variable, "").replace("*", "").strip()
            if body in ("", "+"):
                amount = 1
            elif body == "-":
                amount = -1
            else:
                try:
                    amount = int(body)
                except ValueError:
                    return None
            coefficient += weight * amount
        else:
            if not re.fullmatch(r"\d+", term):
                return None
            constant += weight * int(term)
    return coefficient, constant


def method_linear_equation(question: str) -> tuple[str, list[str]] | None:
    """Balance: subtract the same thing from both sides until the variable stands alone."""
    match = _SOLVE_LINEAR.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    equation, variable = match.group(1), match.group(2)
    if equation.count("=") != 1:
        return None
    left, right = equation.split("=")
    left_terms = _linear_terms(left, variable)
    right_terms = _linear_terms(right, variable)
    if left_terms is None or right_terms is None:
        return None
    left_coefficient = left_terms[0] - right_terms[0]
    left_constant = left_terms[1] - right_terms[1]
    if left_coefficient == 0:
        raise ConceptError("the variable cancels: the equation does not pin it down")
    value = Fraction(-left_constant, left_coefficient)
    rendered = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    return rendered, [
        f"collect {variable} on one side: {left_coefficient}*{variable} = {-left_constant}",
        f"divide both sides by {left_coefficient}",
        "whatever is done to one side is done to the other, which is why it stays equal",
    ]


_DERIVATIVE = re.compile(
    r"^(?:what is |find |calculate )?(?:the )?(?:(\w+) )?derivative of (.+)"
    r"(?: (?:with respect to|wrt|w\.r\.t\.?) ([a-z]))?$", re.IGNORECASE)


def method_power_rule(question: str) -> tuple[str, list[str]] | None:
    """d/dx x^n = n*x^(n-1), and a sum differentiates term by term."""
    text = " ".join(question.split()).rstrip("?.")
    match = _DERIVATIVE.match(text)
    if not match:
        return None
    order_word, body, variable = match.group(1), match.group(2), match.group(3)
    order = 1
    if order_word:
        order = {"first": 1, "second": 2, "third": 3, "fourth": 4}.get(order_word.lower())
        if order is None:
            raise ConceptError(f"unknown derivative order {order_word!r}")
    try:
        polynomial = axioms.canonical(body)
    except axioms.AxiomError:
        return None
    if variable is None:
        variables = {name for monomial in polynomial for name, _ in monomial}
        if len(variables) != 1:
            return None
        variable = variables.pop()
    variable = variable.lower()
    for _ in range(order):
        derived: dict[tuple, Fraction] = {}
        for monomial, coefficient in polynomial.items():
            for position, (name, exponent) in enumerate(monomial):
                if name != variable:
                    continue
                reduced = list(monomial)
                if exponent == 1:
                    reduced.pop(position)
                else:
                    reduced[position] = (name, exponent - 1)
                key = tuple(sorted(reduced))
                derived[key] = derived.get(key, Fraction(0)) + coefficient * exponent
                break
        polynomial = {monomial: value for monomial, value in derived.items() if value}
    if not polynomial:
        return "0", ["every term lost its variable exactly once, so the derivative is 0"]
    return _render_polynomial(polynomial), [
        f"differentiate term by term with respect to {variable}",
        "each term c*x^n becomes (c*n)*x^(n-1); constants vanish",
        "repeat once more for every further derivative",
    ]


def _render_polynomial(polynomial: dict) -> str:
    terms: list[str] = []
    for monomial in sorted(polynomial, key=lambda item: (-sum(e for _, e in item), item)):
        coefficient = polynomial[monomial]
        body = "*".join(name if exponent == 1 else f"{name}**{exponent}"
                        for name, exponent in monomial)
        if body:
            terms.append(f"{coefficient}*{body}")
        else:
            terms.append(str(coefficient))
    return " + ".join(terms).replace("+ -", "- ")


_POOL = re.compile(
    r"^(?:when |calculate )?(\w+) letters? picked without replacement from (.+)$", re.IGNORECASE)
_EVENT = re.compile(r"(?:what is|give|calculate) prob of (.+)$", re.IGNORECASE)
_SEQUENCE = re.compile(r"^sequence ([a-z]+)$", re.IGNORECASE)
_LEVEL_SET = re.compile(r"^picking (.+)$", re.IGNORECASE)
_BRACED = re.compile(r"^\{([a-z]: \d+(?:, [a-z]: \d+)*)\}$")
_LEVEL_TERM = re.compile(r"^(\d+) ([a-z])$")


def _pool_counts(text: str) -> dict[str, int] | None:
    braced = _BRACED.match(text.strip())
    if braced:
        counts = {}
        for entry in braced.group(1).split(", "):
            letter, _, number = entry.partition(": ")
            counts[letter] = int(number)
        return counts
    body = text.strip()
    if body and body.isalpha():
        counts: dict[str, int] = {}
        for letter in body:
            counts[letter] = counts.get(letter, 0) + 1
        return counts
    return None


def method_without_replacement(question: str) -> tuple[str, list[str]] | None:
    """Without replacement, each draw multiplies by (what is left) / (how many are left)."""
    text = " ".join(question.split()).rstrip("?.")
    if " when " in text:
        event_text, _, description = text.partition(" when ")
    elif ". " in text:
        description, _, event_text = text.partition(". ")
    else:
        return None
    picked = _POOL.match(description.strip())
    event = _EVENT.search(event_text.strip())
    if not picked or not event:
        return None
    pool = _pool_counts(picked.group(2))
    samples = {"two": 2, "three": 3, "four": 4, "five": 5}.get(picked.group(1).lower())
    if pool is None or samples is None:
        return None
    total = sum(pool.values())
    sequence = _SEQUENCE.match(event.group(1).strip())
    if sequence:
        letters = sequence.group(1)
        remaining = dict(pool)
        left = total
        probability = Fraction(1)
        for letter in letters:
            if remaining.get(letter, 0) <= 0:
                return "0", ["a letter that has run out cannot be drawn"]
            probability *= Fraction(remaining[letter], left)
            remaining[letter] -= 1
            left -= 1
        return str(probability), [
            f"the first draw has {total} letters to choose from, the next has one fewer",
            "each draw multiplies the running probability",
        ]
    level = _LEVEL_SET.match(event.group(1).strip())
    if level:
        wanted: dict[str, int] = {}
        for chunk in re.split(r",\s*|\s+and\s+", level.group(1).strip()):
            term = _LEVEL_TERM.match(chunk.strip())
            if not term:
                return None
            wanted[term.group(2)] = wanted.get(term.group(2), 0) + int(term.group(1))
        if sum(wanted.values()) != samples:
            return None
        ways = 1
        for letter, count in wanted.items():
            if count > pool.get(letter, 0):
                return "0", ["the bag does not hold that many of that letter"]
            ways *= _choose(pool[letter], count)
        return str(Fraction(ways, _choose(total, samples))), [
            "count the orders that give the set: each letter contributes its own choice count",
            "divide by the number of ways to draw that many letters at all",
        ]
    return None


def _choose(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    total = 1
    for step in range(k):
        total = total * (n - step) // (step + 1)
    return total


_CLOCK = r"(\d{1,2}):(\d{2}) (AM|PM)"
_TIME_SHIFT = re.compile(
	rf"^what is (\d+) minutes (after|before) {_CLOCK}$", re.IGNORECASE)
_TIME_GAP = re.compile(
	rf"^how many minutes are there between {_CLOCK} and {_CLOCK}$", re.IGNORECASE)


def _minutes_after_midnight(hour: str, minute: str, meridiem: str) -> int:
    """""12:00 AM" is 0 minutes, "12:00 PM" is 720: a day is a circle of 1440 minutes."""
    hours = int(hour) % 12
    if meridiem.upper() == "PM":
        hours += 12
    return hours * 60 + int(minute)


def _clock_from_minutes(minutes: int) -> str:
    minutes %= 24 * 60
    hour24, minute = divmod(minutes, 60)
    meridiem = "AM" if hour24 < 12 else "PM"
    return f"{(hour24 - 1) % 12 + 1}:{minute:02} {meridiem}"


def method_clock(question: str) -> tuple[str, list[str]] | None:
    """Clock arithmetic is addition modulo a day: 24 * 60 = 1440 minutes."""
    text = " ".join(question.split()).rstrip("?.")
    between = _TIME_GAP.match(text)
    if between:
        start = _minutes_after_midnight(*between.group(1, 2, 3))
        end = _minutes_after_midnight(*between.group(4, 5, 6))
        return str((end - start) % (24 * 60)), [
            f"put both times on one line: {start} and {end} minutes after midnight",
            "a gap that crosses midnight is measured by going all the way round",
        ]
    shifted = _TIME_SHIFT.match(text)
    if not shifted:
        return None
    duration, direction = int(shifted.group(1)), shifted.group(2).lower()
    clock = _minutes_after_midnight(*shifted.group(3, 4, 5))
    target = clock + duration if direction == "after" else clock - duration
    return _clock_from_minutes(target), [
        f"{_clock_from_minutes(clock)} is {clock} minutes after midnight",
        f"{direction} {_duration_text(duration)}: {clock} -> {target}",
        "take the total modulo 1440 and read it back as a time",
    ]


def _duration_text(minutes: int) -> str:
    return f"{minutes} minutes"


_SORT = re.compile(
    r"^(?:sort|put|order)\s+(.+?)(?:\s+in\s+(ascending|descending|increasing|decreasing)\s+order)?$",
    re.IGNORECASE)
_KTH_OPTIONS = re.compile(
    r"^which is the (?:(\w+)\s+)?(biggest|largest|smallest) value\??\s*(.*)$", re.IGNORECASE)
_KTH_LIST = re.compile(
    r"^what is the (?:(\w+)\s+)?(biggest|largest|smallest) value in\s+(.+)$", re.IGNORECASE)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_OPTION = re.compile(r"\(([a-z])\)\s*([^()]+?)(?=\s*\([a-z]\)|$)")


def _values(text: str) -> list[Fraction] | None:
    parts = [part for part in re.split(r",\s*|\s+and\s+", text) if part.strip()]
    try:
        return [Fraction(part.strip()) for part in parts]
    except (ValueError, ZeroDivisionError):
        return None


def _insertion_sort(values: list[Fraction], descending: bool) -> tuple[list[Fraction], int]:
    """Sorting is repeated comparison: put each value where it belongs among the ones already placed."""
    ordered: list[Fraction] = []
    comparisons = 0
    for value in values:
        position = len(ordered)
        while position:
            comparisons += 1
            left = ordered[position - 1]
            if (left < value) if descending else (left > value):
                position -= 1
            else:
                break
        ordered.insert(position, value)
    return ordered, comparisons


def _render_value(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def method_sort(question: str) -> tuple[str, list[str]] | None:
    """Sorting is repeated comparison: no arithmetic, only "is this one bigger?"."""
    match = _SORT.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    values = _values(match.group(1))
    if not values:
        return None
    descending = (match.group(2) or "ascending").lower() in ("descending", "decreasing")
    ordered, comparisons = _insertion_sort(values, descending)
    return ", ".join(_render_value(value) for value in ordered), [
        "compare two values at a time and keep the winner in place",
        f"{comparisons} comparisons were enough to place all {len(values)} values",
        "an order that never contradicts a comparison is the order",
    ]


def method_kth(question: str) -> tuple[str, list[str]] | None:
    """The k-th biggest needs k passes of comparison, not a full sort."""
    text = " ".join(question.split()).rstrip("?.")
    listed = _KTH_LIST.match(text)
    if listed:
        ordinal, direction, body = listed.group(1), listed.group(2).lower(), listed.group(3)
        values = _values(body)
        if not values:
            return None
        rank = 1 if not ordinal else _ORDINAL.get(ordinal.lower())
        if rank is None or not 1 <= rank <= len(values):
            return None
        ordered, _ = _insertion_sort(values, direction in ("biggest", "largest"))
        return _render_value(ordered[rank - 1]), [
            "put the values in order by comparison",
            f"the {rank} value in that order is the one asked for",
        ]
    options = _KTH_OPTIONS.match(text)
    if not options:
        return None
    ordinal, direction, body = options.group(1), options.group(2).lower(), options.group(3)
    pairs = _OPTION.findall(body)
    if not pairs:
        return None
    try:
        values = {letter: Fraction(text_value.strip()) for letter, text_value in pairs}
    except (ValueError, ZeroDivisionError):
        return None
    rank = 1 if not ordinal else _ORDINAL.get(ordinal.lower())
    if rank is None or not 1 <= rank <= len(values):
        return None
    ordered, _ = _insertion_sort(list(values.values()), direction in ("biggest", "largest"))
    wanted = ordered[rank - 1]
    for letter, value in values.items():
        if value == wanted:
            return letter, [
                "compare the options two at a time",
                f"the {rank} {'largest' if direction in ('biggest', 'largest') else 'smallest'} "
                f"value is {_render_value(wanted)}, which is option ({letter})",
            ]
    return None


_CLOSEST_OPTIONS = re.compile(r"^which is the (?:closest|nearest) to\s+(.+)$", re.IGNORECASE)
_CLOSEST_LIST = re.compile(r"^what is the (?:closest|nearest) to\s+(.+?)\s+in\s+(.+)$", re.IGNORECASE)


def method_closest(question: str) -> tuple[str, list[str]] | None:
    """Closest is a comparison of distances: |value - target|, nothing else."""
    text = " ".join(question.split()).rstrip("?.")
    with_options = _CLOSEST_OPTIONS.match(text)
    if with_options:
        target_text, _, listing = with_options.group(1).partition("?")
        target = _values(target_text)
        pairs = _OPTION.findall(listing)
        if not target or len(target) != 1 or not pairs:
            return None
        try:
            options = {letter: Fraction(value.strip()) for letter, value in pairs}
        except (ValueError, ZeroDivisionError):
            return None
        best, best_distance = None, None
        steps = [f"write every option as a distance from {_render_value(target[0])}"]
        for letter, value in options.items():
            distance = abs(value - target[0])
            steps.append(f"({letter}) {_render_value(value)} is {_render_value(distance)} away")
            if best_distance is None or distance < best_distance or (
                    distance == best_distance and letter < best):
                best, best_distance = letter, distance
        return best, steps[:MAX_STEPS]
    listed = _CLOSEST_LIST.match(text)
    if not listed:
        return None
    target = _values(listed.group(1))
    values = _values(listed.group(2))
    if not target or len(target) != 1 or not values:
        return None
    best, best_distance = None, None
    for value in values:
        distance = abs(value - target[0])
        if best_distance is None or distance < best_distance:
            best, best_distance = value, distance
    return _render_value(best), [
        f"measure each candidate by its distance from {_render_value(target[0])}",
        f"the smallest distance is {_render_value(best_distance)}",
    ]


_COLLECT = re.compile(r"^collect the terms in\s+(.+)$", re.IGNORECASE)
_TERM = re.compile(r"^([+-]?)(\d*)\*?([a-z])?(?:\*\*(\d+))?$")


def method_collect(question: str) -> tuple[str, list[str]] | None:
    """Collecting like terms is addition with the letter held aside: add the coefficients."""
    match = _COLLECT.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    body = match.group(1).replace(" ", "")
    terms = re.findall(r"[+-]?[^+-]+", body)
    if not terms:
        return None
    coefficients: dict[tuple[str, int], int] = {}
    order: list[tuple[str, int]] = []
    for term in terms:
        parsed = _TERM.match(term)
        if not parsed:
            return None
        sign, digits, variable, power = parsed.groups()
        coefficient = int(digits) if digits else 1
        if sign == "-":
            coefficient = -coefficient
        key = (variable or "", int(power) if power else (1 if variable else 0))
        if key not in coefficients:
            coefficients[key] = 0
            order.append(key)
        coefficients[key] = _add_signed(coefficients[key], coefficient)
    parts: list[str] = []
    for key in order:
        value = coefficients[key]
        if value == 0:
            continue
        variable, power = key
        if variable:
            body_text = variable if power == 1 else f"{variable}**{power}"
            parts.append(f"{value}*{body_text}")
        else:
            parts.append(str(value))
    answer = " + ".join(parts).replace("+ -", "- ") if parts else "0"
    return answer, [
        "terms with the same letter and the same power are the same kind of thing",
        "add the coefficients and keep the letter: this is the distributive law backwards",
    ]


_EVALUATE = re.compile(
    r"^let\s+([a-z])\(([a-z])\)\s*=\s*(.+?)\.?\s*what is\s+\1\(\s*(-?\d+)\s*\)$",
    re.IGNORECASE)


def method_evaluate(question: str) -> tuple[str, list[str]] | None:
    """Evaluating is Horner's rule: multiply the running total by x, then add the next coefficient."""
    match = _EVALUATE.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    _, variable, body, point = match.group(1, 2, 3, 4)
    try:
        polynomial = axioms.canonical(body)
    except axioms.AxiomError:
        return None
    variable = variable.lower()
    coefficients: dict[int, int] = {0: 0}
    for monomial, coefficient in polynomial.items():
        power = 0
        for name, exponent in monomial:
            if name != variable:
                return None
            power += exponent
        if coefficient.denominator != 1:
            return None
        coefficients[power] = coefficients.get(power, 0) + int(coefficient)
    value = int(point)
    total = 0
    steps = [f"write {body.strip()} in powers of {variable}, highest first"]
    for power in range(max(coefficients), -1, -1):
        running = _signed_multiply(total, value)
        coefficient = coefficients.get(power, 0)
        total = _add_signed(running, coefficient)
        steps.append(f"total = {running} + ({coefficient}) = {total}")
    return str(total), steps[:MAX_STEPS]
_IS_FACTOR = re.compile(r"^is\s+(\d+)\s+a (multiple|factor) of\s+(\d+)$", re.IGNORECASE)


def method_factor_test(question: str) -> tuple[str, list[str]] | None:
    """Divisibility is a remainder test: something divides exactly when the remainder is zero."""
    match = _IS_FACTOR.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    subject, relation, other = int(match.group(1)), match.group(2).lower(), int(match.group(3))
    if subject == 0:
        return None
    dividend, divisor = (subject, other) if relation == "multiple" else (other, subject)
    quotient, remainder = _divide_magnitudes(dividend, divisor)
    answer = "True" if remainder == 0 else "False"
    return answer, [
        f"divide {dividend} by {divisor}: {dividend} = {quotient} * {divisor} + {remainder}",
        f"a factor divides with no remainder, so the answer is {answer}",
    ]


_NEXT = re.compile(r"^(?:what is the next term in|what comes next:?|what is next in)\s+(.+)$",
                   re.IGNORECASE)


def method_finite_differences(question: str) -> tuple[str, list[str]] | None:
    """A sequence with constant k-th differences is a degree-k polynomial: extend the table."""
    match = _NEXT.match(" ".join(question.split()).rstrip("?."))
    if not match:
        return None
    terms = [Fraction(part) for part in
             re.split(r",\s*", match.group(1)) if part.strip()]
    if len(terms) < 2:
        return None
    row = list(terms)
    value = row[-1]
    steps = ["take differences of the terms until the row is constant"]
    while len(row) > 1:
        row = [row[index + 1] - row[index] for index in range(len(row) - 1)]
        value = value + row[-1]
        steps.append(f"next difference {row[-1]}")
    return (str(value.numerator) if value.denominator == 1 else
            f"{value.numerator}/{value.denominator}"), steps[:MAX_STEPS]


METHODS = {
    "column_addition": method_add_sub,
    "partial_products": method_multiply,
    "long_division": method_divide,
    "remainder": method_remainder,
    "euclid": method_gcd,
    "lcm_from_gcd": method_lcm,
    "trial_division": method_prime_factors,
    "positional_notation": method_place_value,
    "rounding": method_rounding,
    "base_notation": method_base_conversion,
    "base_carrying": method_base_arithmetic,
    "balancing": method_linear_equation,
    "power_rule": method_power_rule,
    "without_replacement": method_without_replacement,
    "finite_differences": method_finite_differences,
    "clock_arithmetic": method_clock,
    "sort_by_comparison": method_sort,
    "kth_by_comparison": method_kth,
    "nearest_by_distance": method_closest,
    "collect_like_terms": method_collect,
    "evaluate_by_horner": method_evaluate,
    "remainder_test": method_factor_test,
}


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Concept:
    """One principle, the method that demonstrates it, and the rows it explains."""

    id: str
    topic: str
    statement: str
    rationale: str
    method: str
    modules: tuple[str, ...]
    compares_as: str = "text"

    def answer_of(self, question: str) -> tuple[str, list[str]] | None:
        return METHODS[self.method](question)


CONCEPTS: tuple[Concept, ...] = (
    Concept(
        id="arithmetic/addition-by-place-value",
        topic="arithmetic",
        statement=(
            "To add two numbers, line up the places, add column by column from the "
            "right, and carry one into the next column for every ten the column "
            "reaches. Subtraction is the same table run backwards, borrowing one "
            "ten from the column on the left when a column would go below zero."
        ),
        rationale=(
            "A numeral is a count of tens and ones. Adding the ones separately and "
            "the tens separately gives the same total as adding the numbers, because "
            "the order and grouping of a sum does not change it. A column that "
            "reaches ten is exactly one more of the next place, so carrying is "
            "renaming, not a trick."
        ),
        method="column_addition",
        modules=("arithmetic__add_or_sub",),
        compares_as="number",
    ),
    Concept(
        id="arithmetic/multiplication-by-partial-products",
        topic="arithmetic",
        statement=(
            "To multiply, multiply by one digit of one factor at a time, shifting "
            "each partial product one place left, and add the partial products."
        ),
        rationale=(
            "Multiplication distributes over addition: 123 * 45 is 123 * 40 plus "
            "123 * 5. Shifting a partial product left multiplies it by ten, which is "
            "why the rows telescope into the product."
        ),
        method="partial_products",
        modules=("arithmetic__mul",),
        compares_as="number",
    ),
    Concept(
        id="arithmetic/division-as-repeated-subtraction",
        topic="arithmetic",
        statement=(
            "Divide by asking how many times the divisor fits: each digit of the "
            "quotient counts subtractions in one column, and what cannot be "
            "subtracted again is the remainder. A remainder is written as a "
            "fraction and reduced by dividing out common factors."
        ),
        rationale=(
            "Division is the inverse of multiplication. If dividend = quotient * "
            "divisor + remainder, then subtracting the divisor quotient times "
            "leaves the remainder, and no smaller count of subtractions would. "
            "Reducing a fraction by a common factor changes how it is written, not "
            "what it is."
        ),
        method="long_division",
        modules=("arithmetic__div",),
        compares_as="number",
    ),
    Concept(
        id="arithmetic/remainders-are-bounded",
        topic="arithmetic",
        statement=(
            "The remainder of a division is what is left once the divisor has been "
            "subtracted as often as it fits, so it is always smaller than the divisor."
        ),
        rationale=(
            "If the remainder were as large as the divisor, one more subtraction "
            "would have fitted, contradicting the count in the quotient."
        ),
        method="remainder",
        modules=("numbers__div_remainder",),
        compares_as="number",
    ),
    Concept(
        id="numbers/greatest-common-divisor-by-euclid",
        topic="numbers",
        statement=(
            "The greatest common divisor of two numbers is unchanged when the larger "
            "is replaced by its remainder on division by the smaller, so repeat that "
            "step until the remainder is zero; the last non-zero remainder is the answer."
        ),
        rationale=(
            "Any number dividing both numbers also divides their difference, and "
            "therefore the remainder. The pair keeps the same set of divisors while "
            "getting smaller, so the process must stop, and it stops at the largest "
            "shared divisor."
        ),
        method="euclid",
        modules=("numbers__gcd",),
        compares_as="number",
    ),
    Concept(
        id="numbers/least-common-multiple-from-the-gcd",
        topic="numbers",
        statement=(
            "The least common multiple of two numbers is their product divided by "
            "their greatest common divisor - which is why the common denominator of "
            "two fractions is found from the gcd of their denominators."
        ),
        rationale=(
            "Every common multiple is a multiple of the least one, and the product "
            "counts each shared factor twice; dividing by the gcd removes the "
            "duplication exactly once."
        ),
        method="lcm_from_gcd",
        modules=("numbers__lcm",),
        compares_as="number",
    ),
    Concept(
        id="numbers/prime-factorisation-by-trial-division",
        topic="numbers",
        statement=(
            "Every whole number above one is a product of primes, and the primes are "
            "found by dividing out the smallest prime that fits, then the next, and "
            "so on; the factorisation is unique up to order."
        ),
        rationale=(
            "If a number had two different prime factorisations, their smallest "
            "difference would be a number smaller than either - which no prime can "
            "split. Testing primes only up to the square root is enough, because a "
            "number with two larger factors would exceed the number itself."
        ),
        method="trial_division",
        modules=("numbers__list_prime_factors",),
        compares_as="list",
    ),
    Concept(
        id="numbers/positional-notation",
        topic="numbers",
        statement=(
            "A numeral is a sum of digits, each multiplied by the base raised to its "
            "position counted from the right: 407 is 4*100 + 0*10 + 7*1. Asking for "
            "'the tens digit' is asking for the digit in position one."
        ),
        rationale=(
            "Position is what lets a small alphabet of digits name every number: "
            "each step left multiplies the digit's worth by the base. This is why "
            "zero is indispensable - it holds a position that would otherwise vanish."
        ),
        method="positional_notation",
        modules=("numbers__place_value",),
        compares_as="number",
    ),
    Concept(
        id="numbers/rounding-by-inspection",
        topic="numbers",
        statement=(
            "To round, keep the digits up to the requested place and look at the "
            "next digit: below five it is dropped, five or above it raises the last "
            "kept digit by one. An exact half rounds away from zero."
        ),
        rationale=(
            "Rounding replaces a number by the nearest number with fewer digits, so "
            "the only digit that can change the choice is the first one discarded; "
            "everything further right is smaller than the gap between the candidates."
        ),
        method="rounding",
        modules=("numbers__round_number",),
        compares_as="number",
    ),
    Concept(
        id="numbers/base-conversion",
        topic="numbers",
        statement=(
            "Changing base changes how a number is written, not what it is: read the "
            "numeral as a sum of digit * base^position, then collect the remainders "
            "of repeated division by the new base, right to left."
        ),
        rationale=(
            "The remainder of dividing by the base is exactly the last digit in that "
            "base, so each division peels off one digit and the number shrinks. "
            "Nothing is approximated; the two numerals name the same count."
        ),
        method="base_notation",
        modules=("numbers__base_conversion",),
    ),
    Concept(
        id="arithmetic/carrying-in-any-base",
        topic="arithmetic",
        statement=(
            "Column addition is the same in every base: a column carries one place "
            "left when it reaches the base. Base two carries at two, base sixteen at "
            "sixteen."
        ),
        rationale=(
            "Carrying is renaming a full group of the base as one copy of the next "
            "place up. Which base is being used decides how many units make a full "
            "group, and nothing else."
        ),
        method="base_carrying",
        modules=("arithmetic__add_or_sub_in_base",),
    ),
    Concept(
        id="algebra/linear-equations-by-balancing",
        topic="algebra",
        statement=(
            "To solve a linear equation, collect the unknown on one side and the "
            "numbers on the other by doing the same operation to both sides, then "
            "divide by the coefficient of the unknown."
        ),
        rationale=(
            "An equation is a claim that two expressions have the same value. Any "
            "operation applied to both sides preserves that claim, so the steps are "
            "reversible; the last step leaves the unknown alone on one side, which "
            "is the solution."
        ),
        method="balancing",
        modules=("algebra__linear_1d",),
        compares_as="number",
    ),
    Concept(
        id="calculus/derivative-by-the-power-rule",
        topic="calculus",
        statement=(
            "Differentiate a polynomial term by term: c*x^n becomes (c*n)*x^(n-1), "
            "and a constant term becomes zero. Repeating the rule n times turns "
            "x^n into n*(n-1)*...*1."
        ),
        rationale=(
            "The derivative measures how fast a term grows when x grows a little. "
            "For x^n, growing x by h raises the term by n*x^(n-1) copies of h plus "
            "terms that shrink away as h shrinks, which is exactly (x^n)' = "
            "n*x^(n-1) - the reduction in power is the price of the coefficient."
        ),
        method="power_rule",
        modules=("calculus__differentiate",),
        compares_as="polynomial",
    ),
    Concept(
        id="probability/sampling-without-replacement",
        topic="probability",
        statement=(
            "When things are drawn without replacement, the chance of a particular "
            "sequence is the product of each draw's chance given the draws before it: "
            "(what is left of that kind) over (how many are left at all)."
        ),
        rationale=(
            "Each draw removes one item, so the counts in the numerator and the "
            "denominator both fall. Multiplying conditional chances in order is the "
            "multiplication rule; for a set rather than a sequence, count the orders "
            "that give the set and divide by the orders that draw that many at all."
        ),
        method="without_replacement",
        modules=("probability__swr_p_sequence", "probability__swr_p_level_set"),
        compares_as="number",
    ),
    Concept(
        id="algebra/sequences-are-polynomials",
        topic="algebra",
        statement=(
            "If the differences of a sequence settle down, the sequence is a "
            "polynomial in the term number. Build the difference table, extend it by "
            "one, and add back up to get the next term."
        ),
        rationale=(
            "Taking differences lowers the degree of a polynomial by one, so a "
            "degree-k sequence has constant k-th differences. A polynomial is the "
            "only thing that keeps all its differences consistent, which is why the "
            "extension is forced rather than guessed."
        ),
        method="finite_differences",
        modules=("algebra__sequence_next_term",),
        compares_as="number",
    ),
    Concept(
        id="measurement/clock-arithmetic",
        topic="measurement",
        statement=(
            "Time of day is arithmetic modulo a day: 24 * 60 = 1440 minutes. Adding a "
            "duration adds minutes and wraps around midnight; the gap between two "
            "times is the same subtraction taken the long way round when it crosses."
        ),
        rationale=(
            "A clock is a circle, so two times are equal when they differ by a whole "
            "day. That is exactly modular arithmetic, and it is why 11:30 PM plus 90 "
            "minutes is 1:00 AM and not 25:00."
        ),
        method="clock_arithmetic",
        modules=("measurement__time",),
        compares_as="either",
    ),
    Concept(
        id="comparison/sorting-by-comparison",
        topic="comparison",
        statement=(
            "Sorting is repeated comparison: take the values one at a time and insert "
            "each where it belongs among those already placed. No arithmetic beyond "
            "'is this one smaller?' is needed."
        ),
        rationale=(
            "If every adjacent pair is in the right order, the whole list is: a "
            "contradiction anywhere would have to appear at some neighbouring pair. "
            "So deciding the order pairwise decides it completely."
        ),
        method="sort_by_comparison",
        modules=("comparison__sort",),
        compares_as="number_list",
    ),
    Concept(
        id="comparison/kth-value-by-comparison",
        topic="comparison",
        statement=(
            "The k-th biggest or smallest value is found by comparison alone: order "
            "the candidates, or count how many beat each one, and take the k-th."
        ),
        rationale=(
            "Rank is defined by counting: a value is k-th exactly when k - 1 values "
            "beat it. Nothing about the sizes themselves enters the definition, which "
            "is why only comparisons are needed."
        ),
        method="kth_by_comparison",
        modules=("comparison__kth_biggest",),
        compares_as="either",
    ),
    Concept(
        id="comparison/closest-by-distance",
        topic="comparison",
        statement=(
            "The closest of several values to a target is the one with the smallest "
            "distance |value - target|; closeness is a comparison of distances, not of "
            "sizes."
        ),
        rationale=(
            "Distance is symmetric and non-negative, so the target can be to the left "
            "or the right of a candidate without changing how far away it is. This is "
            "why the closest value can be smaller or larger than the target."
        ),
        method="nearest_by_distance",
        modules=("comparison__closest",),
        compares_as="either",
    ),
    Concept(
        id="algebra/collecting-like-terms",
        topic="algebra",
        statement=(
            "Terms that are the same except for their coefficient can be added: "
            "178*z - 85*z - 94*z becomes (178 - 85 - 94)*z. This is addition with the "
            "letter held aside, and it is the distributive law read backwards."
        ),
        rationale=(
            "a*c + b*c = (a + b)*c for every c, so a pile of equal-letter terms is one "
            "term whose coefficient is the sum. Nothing is assumed about the letter, "
            "which is why the rule works for every value it could take."
        ),
        method="collect_like_terms",
        modules=("polynomials__collect",),
        compares_as="polynomial",
    ),
    Concept(
        id="algebra/evaluation-by-horner",
        topic="algebra",
        statement=(
            "To evaluate a polynomial, start from the highest power and repeatedly do "
            "total = total * x + next coefficient. The powers never need to be computed."
        ),
        rationale=(
            "Expanding shows why: total * x + c multiplies every earlier term by x and "
            "adds the new one, which is exactly the next column of the polynomial. This "
            "is why one multiply and one add per term is enough."
        ),
        method="evaluate_by_horner",
        modules=("polynomials__evaluate",),
        compares_as="number",
    ),
    Concept(
        id="numbers/divisibility-is-a-remainder-test",
        topic="numbers",
        statement=(
            "One number is a factor of another exactly when dividing leaves remainder "
            "zero, and it is a multiple exactly when the division the other way round "
            "leaves none."
        ),
        rationale=(
            "Remainder zero means the divisor can be subtracted a whole number of "
            "times with nothing left, which is what 'divides it' means; any other "
            "remainder is the leftover that forbids it."
        ),
        method="remainder_test",
        modules=("numbers__is_factor",),
        compares_as="text",
    ),
)


# --------------------------------------------------------------------------- #
# replay: a concept is only written if it reproduces the rows it explains
# --------------------------------------------------------------------------- #


def _same(claimed: str, produced: str, compares_as: str) -> bool:
    """Compare in the domain the concept speaks: number, list, polynomial or text."""
    claimed, produced = claimed.strip(), produced.strip()
    if compares_as == "number":
        try:
            return Fraction(claimed) == Fraction(produced)
        except (ValueError, ZeroDivisionError):
            return False
    if compares_as == "list":
        def split(text: str) -> list[int] | None:
            try:
                return [int(part) for part in text.replace(",", " ").split()]
            except ValueError:
                return None
        return split(claimed) == split(produced)
    if compares_as == "number_list":
        def as_numbers(text: str) -> list[Fraction] | None:
            try:
                return [Fraction(part.strip())
                        for part in re.split(r",\s*", text) if part.strip()]
            except (ValueError, ZeroDivisionError):
                return None
        return as_numbers(claimed) == as_numbers(produced)
    if compares_as == "either":
        try:
            return Fraction(claimed) == Fraction(produced)
        except (ValueError, ZeroDivisionError):
            return claimed == produced
    if compares_as == "polynomial":
        try:
            return axioms.equivalent(claimed, produced)
        except (axioms.AxiomError, ValueError):
            return False
    return claimed == produced


def replay(concept: Concept, rows: list[dict]) -> dict:
    """Run ``concept``'s method over every row it claims, and count what it reproduces."""
    compared = 0
    reproduced = 0
    counterexamples: list[dict] = []
    examples: list[dict] = []
    for row in rows:
        if row.get("module") not in concept.modules:
            continue
        outcome = concept.answer_of(row["question"])
        if outcome is None:
            continue
        produced, steps = outcome
        compared += 1
        if _same(row["answer"], produced, concept.compares_as):
            reproduced += 1
            examples.append({"question": row["question"], "answer": row["answer"],
                             "steps": steps})
        elif len(counterexamples) < 5:
            counterexamples.append({"question": row["question"], "stored": row["answer"],
                                    "recomputed": produced})
    return {"compared": compared, "reproduced": reproduced,
            "counterexamples": counterexamples, "examples": examples}


def _best_example(examples: list[dict]) -> dict | None:
    """The shortest example that still shows the method working on something real."""
    if not examples:
        return None
    pool = examples
    for low, high in ((20, 70), (10, 60)):
        band = [item for item in examples if low <= len(item["question"]) <= high]
        if band:
            pool = band
            break
    # A zero operand makes an example degenerate: 1613.4 * 0 teaches nothing.
    return min(pool, key=lambda item: (bool(re.search(r"(?<![\d.])0(?![\d.])",
                                                      item["question"])),
                                       len(item["question"])))


def build(rows: list[dict], concepts: tuple[Concept, ...] = CONCEPTS, *,
          require_all: bool = True) -> tuple[list[dict], dict]:
    """Replay every concept; raise if any row it claims is not reproduced.

    ``require_all`` is what a typo in a module name trips over: over the real corpus
    every concept must be exercised by at least one row.
    """
    records: list[dict] = []
    failures: list[dict] = []
    for concept in concepts:
        evidence = replay(concept, rows)
        if evidence["compared"] == 0:
            if require_all:
                raise ConceptError(f"{concept.id}: no row of {concept.modules} is explained "
                                   f"by {concept.method}")
            continue
        if evidence["counterexamples"]:
            failures.append({"concept": concept.id, "examples": evidence["counterexamples"]})
            continue
        records.append({
            "id": concept.id,
            "topic": concept.topic,
            "statement": concept.statement,
            "rationale": concept.rationale,
            "method": concept.method,
            "modules": list(concept.modules),
            "worked_example": _best_example(evidence["examples"]),
            "evidence": {"rows_compared": evidence["compared"],
                         "rows_reproduced": evidence["reproduced"],
                         "counterexamples": 0},
            "provenance": {
                "statement_origin": "authored here, original prose; no textbook text copied",
                "method_origin": "independent implementation; the checker that verified the "
                                 "rows is not called",
                "rows": "data/external/deepmind.jsonl",
                "validation": "every claimed row reproduced by the method",
            },
            "schema_version": 1,
            "tool": "ultron_core.principles",
            "tool_version": TOOL_VERSION,
        })
    if failures:
        raise ConceptError(f"{len(failures)} concept(s) did not reproduce their rows "
                           f"(counterexamples below): {json.dumps(failures, indent=2)}")
    summary = {
        "concepts": len(records),
        "rows_available": len(rows),
        "rows_explained": sum(record["evidence"]["rows_reproduced"] for record in records),
        "counterexamples": 0,
    }
    return records, summary


def write(records: list[dict], summary: dict, path: Path, *, rows_path: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    path.write_text(payload, encoding="utf-8")
    corpus_bytes = 0
    corpus_rows = 0
    for line in Path(rows_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            corpus_rows += 1
            corpus_bytes += len(line) + 1
    manifest = {
        "tool": "ultron_core.principles",
        "tool_version": TOOL_VERSION,
        "concepts": len(records),
        "rows_file": rows_path,
        "rows_scanned": corpus_rows,
        "rows_explained": summary["rows_explained"],
        "counterexamples": 0,
        "bytes": len(payload.encode("utf-8")),
        "corpus_bytes": corpus_bytes,
        "compression_ratio": round(len(payload.encode("utf-8")) / corpus_bytes, 6)
        if corpus_bytes else None,
        "concept_bytes_per_explained_row": round(
            len(payload.encode("utf-8")) / max(1, summary["rows_explained"]), 3),
        "validation": "every claimed row reproduced by its method, 0 counterexamples",
    }
    (path.parent / (path.name + ".manifest.json")).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def render_markdown(records: list[dict], manifest: dict) -> str:
    """The catalogue as a page: what the rule is, why it is true, and one worked example."""
    lines = [
        "# The principles, and how they were checked",
        "",
        "These are the rules behind the verified corpus, not copies of it. Each one is a",
        "**method**: given a question of a family, it recomputes the answer by the rule a",
        "textbook would state, without calling the checker that verified the row and -",
        "where the concept *is* the arithmetic - without using the arithmetic shortcut.",
        "",
        f"{manifest['concepts']} principles reproduce **{manifest['rows_explained']:,} of the "
        f"{manifest['rows_scanned']:,}** recomputed rows they claim, with "
        f"**{manifest['counterexamples']} counterexamples**.",
        "",
        "| | |",
        "|---|---|",
        f"| principles | {manifest['concepts']} |",
        f"| rows explained | {manifest['rows_explained']:,} |",
        f"| bytes of principle | {manifest['bytes']:,} |",
        f"| bytes of corpus explained | {manifest['corpus_bytes']:,} |",
        f"| compression | ~{round(1 / manifest['compression_ratio'])}x "
        f"({manifest['compression_ratio'] * 100:.2f}% of the corpus) |",
        "",
        "Regenerate with:",
        "",
        "```bash",
        "python3 -m ultron_core.principles --out data/principles/principles.jsonl \\",
        "    --markdown docs/PRINCIPLES.md",
        "```",
        "",
        "The prose below is written here, from the mathematics. No textbook text is copied:",
        "no reachable textbook passed the licence gate (OpenStax's Prealgebra bundle is",
        "CC BY-NC-SA 4.0, whose non-commercial term is refused outright, and a",
        "no-derivatives licence would forbid compression itself). See",
        "[FREE_MATH_DATA_SOURCES.md](FREE_MATH_DATA_SOURCES.md).",
        "",
    ]
    for record in records:
        lines.append(f"## {record['id']}")
        lines.append("")
        lines.append(record["statement"])
        lines.append("")
        lines.append(f"*Why it is true.* {record['rationale']}")
        lines.append("")
        example = record["worked_example"]
        if example:
            lines.append(f"**Worked example.** {example['question']} → `{example['answer']}`")
            lines.append("")
            lines.append("```")
            for step in example["steps"]:
                lines.append(step)
            lines.append("```")
            lines.append("")
        lines.append(
            f"*Evidence.* {record['evidence']['rows_reproduced']} row(s) of "
            f"`{'`, `'.join(record['modules'])}` reproduced by `{record['method']}`, "
            f"0 counterexamples.")
        lines.append("")
    return "\n".join(lines)


def load_rows(path: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay and write the compressed principles.")
    parser.add_argument("--rows", default=DEFAULT_ROWS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true",
                        help="verify only; write nothing")
    parser.add_argument("--markdown", default="",
                        help="also write the catalogue as a page (e.g. docs/PRINCIPLES.md)")
    args = parser.parse_args(argv)

    if not Path(args.rows).is_file():
        print(f"error: {args.rows} does not exist (import the corpus first)", file=sys.stderr)
        return 2
    rows = load_rows(args.rows)
    try:
        records, summary = build(rows)
    except ConceptError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    manifest = write(records, summary, Path(args.out), rows_path=args.rows)
    if args.markdown:
        target = Path(args.markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_markdown(records, manifest), encoding="utf-8")
        print(f"wrote {target}", file=sys.stderr)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
