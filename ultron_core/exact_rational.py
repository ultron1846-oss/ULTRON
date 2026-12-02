"""Bounded exact-rational parsing shared by ULTRON's deterministic tools.

Fail-closed budgets applied before any value is accepted:
- rational text at most ``MAX_RATIONAL_TEXT_CHARS`` characters,
- decimal/scientific exponent magnitude at most ``MAX_DECIMAL_EXPONENT``,
- reduced numerator and denominator each at most ``MAX_RATIONAL_BITS`` bits.

Nothing in this module approximates: inputs outside the budgets raise instead
of being coerced to a nearby representable value. It performs no model
inference, no training, and no I/O.
"""
from __future__ import annotations

import re
from fractions import Fraction

MAX_RATIONAL_TEXT_CHARS = 2048
MAX_DECIMAL_EXPONENT = 1024
MAX_RATIONAL_BITS = 4096

_RATIONAL_RE = re.compile(
    r"^(?:"
    r"[+-]?\d+/\d+"                                   # exact fraction: 3/2, -1/4
    r"|[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"  # decimal/scientific
    r")$"
)
_DECIMAL_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")


def bound_rational(value: int | Fraction) -> Fraction:
    """Return ``value`` as a :class:`Fraction` within the bit budget.

    Rejects booleans, non-numeric types, and any reduced numerator or
    denominator larger than ``MAX_RATIONAL_BITS`` bits.
    """
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError("value must be an integer or exact rational")
    result = value if isinstance(value, Fraction) else Fraction(value)
    if (
        result.numerator.bit_length() > MAX_RATIONAL_BITS
        or result.denominator.bit_length() > MAX_RATIONAL_BITS
    ):
        raise ValueError(
            f"reduced numerator/denominator exceeds {MAX_RATIONAL_BITS} bits"
        )
    return result


def check_rational_text_budgets(text: str) -> None:
    """Fail-closed budget pre-checks for untrusted rational text.

    Rejects text over ``MAX_RATIONAL_TEXT_CHARS`` and explicit decimal
    exponents over ``MAX_DECIMAL_EXPONENT`` *before* any conversion is
    attempted. This blocks resource-exhaustion inputs such as
    ``Fraction("1e999999999")``, whose evaluation does not terminate in
    reasonable time. It performs no conversion, so it never raises
    ``ZeroDivisionError``; ``ValueError`` means the text is over budget
    and ``TypeError`` means it was not a string.
    """
    if not isinstance(text, str):
        raise TypeError("rational text must be a string")
    if len(text) > MAX_RATIONAL_TEXT_CHARS:
        raise ValueError(
            f"rational text exceeds {MAX_RATIONAL_TEXT_CHARS} characters"
        )
    match = re.search(r"[eE]([+-]?\d+)", text)
    if match is not None and abs(int(match.group(1))) > MAX_DECIMAL_EXPONENT:
        raise ValueError(
            f"decimal exponent magnitude exceeds {MAX_DECIMAL_EXPONENT}"
        )


def parse_fraction_text(text: str) -> Fraction:
    """Parse caller-supplied rational text within the module budgets.

    Like :class:`fractions.Fraction` string parsing — including raising
    ``ZeroDivisionError`` for a zero denominator so callers can classify
    domain errors — but fails closed when the text length, explicit
    decimal exponent, or reduced numerator/denominator bit size exceeds
    this module's budgets. Underscores and the other spellings accepted
    by ``Fraction`` remain accepted.
    """
    check_rational_text_budgets(text)
    result = Fraction(text)
    if (
        result.numerator.bit_length() > MAX_RATIONAL_BITS
        or result.denominator.bit_length() > MAX_RATIONAL_BITS
    ):
        raise ValueError(
            f"reduced numerator/denominator exceeds {MAX_RATIONAL_BITS} bits"
        )
    return result


def _decimal_exponent(text: str) -> int:
    """Return the power of ten in ``text`` (explicit exponent minus fraction digits)."""
    mantissa = text
    explicit = 0
    match = _DECIMAL_EXP_RE.search(mantissa)
    if match:
        explicit = int(match.group(1))
        mantissa = mantissa[: match.start()]
    fraction_digits = 0
    if "." in mantissa:
        fraction_digits = len(mantissa.split(".", 1)[1])
    return explicit - fraction_digits


def parse_bounded_rational(value: int | str | Fraction) -> Fraction:
    """Parse an exact integer, fraction, decimal, or scientific-notation value.

    Accepts ``int``, ``Fraction``, or ``str`` forms such as ``42``, ``3/2``,
    ``0.25``, ``.5``, ``5.``, and ``1e-3``. Booleans, floats, and other types
    raise ``TypeError``. Malformed text, text over ``MAX_RATIONAL_TEXT_CHARS``,
    decimal exponents over ``MAX_DECIMAL_EXPONENT``, and reduced fractions over
    ``MAX_RATIONAL_BITS`` bits raise ``ValueError``.
    """
    if isinstance(value, bool):
        raise TypeError("value must be an integer or exact rational string")
    if isinstance(value, Fraction):
        return bound_rational(value)
    if isinstance(value, int):
        return bound_rational(value)
    if not isinstance(value, str):
        raise TypeError("value must be an integer or exact rational string")

    if len(value) > MAX_RATIONAL_TEXT_CHARS:
        raise ValueError(
            f"rational text exceeds {MAX_RATIONAL_TEXT_CHARS} characters"
        )
    text = value.strip()
    if not text or _RATIONAL_RE.match(text) is None:
        raise ValueError("value is not a valid exact rational")
    if "/" not in text:
        exponent = _decimal_exponent(text)
        if abs(exponent) > MAX_DECIMAL_EXPONENT:
            raise ValueError(
                f"decimal exponent magnitude exceeds {MAX_DECIMAL_EXPONENT}"
            )
    try:
        parsed = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("value is not a valid exact rational") from exc
    return bound_rational(parsed)
