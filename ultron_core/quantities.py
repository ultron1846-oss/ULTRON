"""One coercion to exact rationals, shared by every physical-science module.

Each physics domain (mechanics, circuits, genetics, ...) refuses binary floats and
raises its own error type, because a caller of ``kinetic_energy`` should see a
``MechanicsError`` and not a generic one. What should *not* be copied eighteen
times is the coercion rule itself: ``bool`` is rejected (it subclasses ``int`` and
a quantity built from a flag is a caller bug), ``float`` is rejected (a binary
float almost never equals the decimal the caller wrote), ``Fraction`` and ``int``
pass through exactly, and a decimal string is parsed as an exact rational.

The domain modules keep a one-line ``_exact`` wrapper that supplies their error
class. The rule lives here, once, so a fix to the rule is a fix everywhere.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

__all__ = [
    "QuantitiesError",
    "exact_fraction",
    "is_exact_number",
]


class QuantitiesError(ValueError):
    """A quantity is not an exact rational."""


def exact_fraction(
    value: Any,
    where: str,
    *,
    error: type[Exception] = QuantitiesError,
    noun: str = "quantities",
    hint: str = "",
) -> Fraction:
    """Coerce ``value`` to a :class:`~fractions.Fraction` without rounding.

    ``where`` names the quantity in error messages, ``error`` is the domain's own
    exception type, ``noun`` is what the values are ("probabilities",
    "payoffs"), and ``hint`` appends a domain-specific reason such as
    ``"so equilibria stay exact"``.
    """
    if isinstance(value, bool):
        raise error(f"{where}: booleans are not {noun}")
    if isinstance(value, float):
        suffix = hint if hint else f"so {noun} stay exact"
        raise error(
            f"{where}: floats are refused; pass an int, Fraction or decimal string "
            f"{suffix}"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise error(f"{where}: {value!r} is not an exact number") from None
    raise error(f"{where}: expected a number, got {type(value).__name__}")


def is_exact_number(value: Any) -> bool:
    """True when :func:`exact_fraction` would accept ``value`` without a message."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, Fraction)):
        return True
    if isinstance(value, str):
        try:
            Fraction(value)
        except (ValueError, ZeroDivisionError):
            return False
        return True
    return False
