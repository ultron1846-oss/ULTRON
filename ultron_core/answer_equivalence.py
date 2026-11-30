"""Bounded exact answer equivalence for rational and polynomial math.

Parsing is performed by ULTRON's documented math grammar; no eval/exec or
external symbolic engine is used. Unsupported forms are reported as
unverifiable rather than guessed incorrect.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

from .math_ir import ExprKind
from .math_parser import MathParseError, MathParser
from .math_tokenizer import TokenLimitExceeded
from .polynomial import Polynomial, PolynomialError, PolynomialLimits

MAX_SOURCE_CHARS = 256
MAX_TOKENS = 128
MAX_NESTING = 32
MAX_RATIONAL_BITS = 256

_RATIONAL_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:/[+-]?[0-9]+)?")
_NUMERIC_TYPES = frozenset({"integer", "rational", "number", "numeric"})
_POLYNOMIAL_TYPES = frozenset({"expression", "polynomial", "equation"})
_POLYNOMIAL_LIMITS = PolynomialLimits(
    max_total_degree=8,
    max_terms=128,
    max_exponent=8,
)


@dataclass(frozen=True)
class AnswerEquivalenceResult:
    """Conservative answer comparison result."""

    status: str
    method: str
    reason_code: str | None = None


def _unverifiable(reason_code: str) -> AnswerEquivalenceResult:
    return AnswerEquivalenceResult("unverifiable", "none", reason_code)


def _parse_rational(value: str) -> Fraction:
    if len(value) > MAX_SOURCE_CHARS or not _RATIONAL_PATTERN.fullmatch(value.strip()):
        raise ValueError("invalid rational format")
    result = Fraction(value.strip())
    if (
        abs(result.numerator).bit_length() > MAX_RATIONAL_BITS
        or result.denominator.bit_length() > MAX_RATIONAL_BITS
    ):
        raise OverflowError("rational exceeds exact integer budget")
    return result


def _check_coefficient_budget(polynomial: Polynomial) -> None:
    for _, coefficient in polynomial.terms:
        if (
            abs(coefficient.numerator).bit_length() > MAX_RATIONAL_BITS
            or coefficient.denominator.bit_length() > MAX_RATIONAL_BITS
        ):
            raise OverflowError("polynomial coefficient exceeds exact integer budget")


def _parse_polynomial(value: str) -> tuple[Polynomial, bool]:
    if len(value) > MAX_SOURCE_CHARS:
        raise OverflowError("source exceeds character budget")
    parser = MathParser(
        max_source_chars=MAX_SOURCE_CHARS,
        max_tokens=MAX_TOKENS,
        max_nesting=MAX_NESTING,
    )
    expression = parser.parse(value)
    if expression.kind == ExprKind.EQUAL:
        left = Polynomial.from_expr(expression.args[0], limits=_POLYNOMIAL_LIMITS)
        right = Polynomial.from_expr(expression.args[1], limits=_POLYNOMIAL_LIMITS)
        _check_coefficient_budget(left)
        _check_coefficient_budget(right)
        difference = left.add(
            right.scale(-1, limits=_POLYNOMIAL_LIMITS),
            limits=_POLYNOMIAL_LIMITS,
        )
        _check_coefficient_budget(difference)
        if difference.terms:
            leading_coefficient = difference.terms[-1][1]
            difference = difference.scale(
                Fraction(1, 1) / leading_coefficient,
                limits=_POLYNOMIAL_LIMITS,
            )
            _check_coefficient_budget(difference)
        return difference, True
    polynomial = Polynomial.from_expr(expression, limits=_POLYNOMIAL_LIMITS)
    _check_coefficient_budget(polynomial)
    return polynomial, False


def compare_answer_equivalence(
    expected: str,
    prediction: str,
    answer_type: str,
) -> AnswerEquivalenceResult:
    """Compare exact strings, rationals, or bounded polynomial expressions.

    Rational answers are compared as exact Fractions. Polynomial expressions
    are normalized over Q with degree <= 8, <= 128 terms, and exponent <= 8.
    Polynomial equations are compared after moving all terms to one side and
    normalizing by a non-zero rational scalar. Other answer types remain
    unverifiable unless their canonical strings match exactly.
    """
    if not isinstance(expected, str) or not isinstance(prediction, str):
        return _unverifiable("invalid_input_type")
    if len(expected) > MAX_SOURCE_CHARS or len(prediction) > MAX_SOURCE_CHARS:
        return _unverifiable("source_length_limit")
    if expected.strip() == prediction.strip():
        return AnswerEquivalenceResult("equivalent", "exact_string")
    if not isinstance(answer_type, str) or not answer_type:
        return _unverifiable("unsupported_answer_type")

    if answer_type in _NUMERIC_TYPES:
        try:
            expected_value = _parse_rational(expected)
            prediction_value = _parse_rational(prediction)
        except OverflowError:
            return _unverifiable("rational_resource_limit")
        except (ValueError, ZeroDivisionError):
            return _unverifiable("invalid_rational_format")
        return AnswerEquivalenceResult(
            "equivalent" if expected_value == prediction_value else "not_equivalent",
            "exact_rational_value",
        )

    if answer_type not in _POLYNOMIAL_TYPES:
        return _unverifiable("unsupported_answer_type")
    try:
        expected_polynomial, expected_is_equation = _parse_polynomial(expected)
        prediction_polynomial, prediction_is_equation = _parse_polynomial(prediction)
    except OverflowError:
        return _unverifiable("polynomial_resource_limit")
    except MathParseError as exc:
        message = str(exc)
        if "maximum token count" in message:
            return _unverifiable("token_limit")
        if "maximum" in message:
            return _unverifiable("parser_resource_limit")
        return _unverifiable("parser_rejected")
    except TokenLimitExceeded:
        return _unverifiable("token_limit")
    except PolynomialError as exc:
        reason = "polynomial_resource_limit" if "exceeds" in str(exc) else "unsupported_polynomial"
        return _unverifiable(reason)
    except (TypeError, ValueError, ZeroDivisionError):
        return _unverifiable("unsupported_polynomial")

    if expected_is_equation != prediction_is_equation:
        return AnswerEquivalenceResult("not_equivalent", "exact_polynomial_normalization")
    return AnswerEquivalenceResult(
        "equivalent" if expected_polynomial.terms == prediction_polynomial.terms else "not_equivalent",
        "exact_polynomial_normalization",
    )
