"""Recompute an answer from the question alone — or say that it cannot be done.

Imported maths is only worth having if the answer can be re-derived here, on this
machine, from the question text. "The dataset says 45" is not evidence; "29 +
(53 - -1) - 38 is 45, exactly, and here is the substitution" is.

Nine question templates are understood:

===================================  ============================================
checker                              example
===================================  ============================================
``expression_evaluation``            ``29 + (53 - -1) - 38`` = 45
``division``                         ``Divide 317650 by 22`` = 158825/11
``remainder``                        ``remainder when 12765 is divided by 2286``
``greatest_common_divisor``          ``highest common factor of 8016 and 15469544``
``least_common_denominator``         ``common denominator of 49/480 and 169/108960``
``multiples_and_factors``            ``Is 4611841 a multiple of 13?``
``linear_equation``                  ``Solve 3578*j - 176670 = -348*j for j`` = 45
``comparison``                       ``Is 11041/3 > -8979?`` = True
``polynomial_evaluation``            ``Let q(t) = -t**2 - 276704*t - 1383576. q(-5)``
===================================  ============================================

Everything is exact (``Fraction`` throughout) and everything is refusal-first: a
question that does not match a template returns ``checked: False`` with the
reason, and is never counted as verified. Nothing here parses with ``eval``; the
arithmetic goes through ``ultron_core.axioms``, which uses an AST whitelist.

Deliberately absent: calculus, unit conversion, sequences, probabilities. Those
need real symbolic machinery, and pretending a regex verified a derivative would
be worse than importing nothing.
"""

from __future__ import annotations

from fractions import Fraction
import math
import re

from . import axioms

MAX_QUESTION_CHARS = 400
MAX_ANSWER_CHARS = 80
MAX_POLYNOMIAL_CHARS = 200

# Prefixes a generated question may wear before the expression it asks about.
_EXPRESSION_PREFIXES = (
    "what is the value of ",
    "what is ",
    "calculate ",
    "compute ",
    "expand ",
    "collect the terms in ",
    "evaluate ",
)

_DIVISION = re.compile(r"^divide\s+(-?\d+)\s+by\s+(-?\d+)$", re.IGNORECASE)
_REMAINDER = re.compile(
    r"^calculate the remainder when\s+(-?\d+)\s+is divided by\s+(-?\d+)$", re.IGNORECASE)
_GCD = re.compile(
    r"^calculate the (?:highest common factor|greatest common divisor) of\s+(\d+)\s+and\s+(\d+)$",
    re.IGNORECASE)
_LCM = re.compile(
    r"^calculate the (?:common denominator|least common multiple) of\s+(-?\d+)/(\d+)\s+and\s+(-?\d+)/(\d+)$",
    re.IGNORECASE)
_MULTIPLE = re.compile(r"^is\s+(\d+)\s+a (multiple|factor) of\s+(\d+)$", re.IGNORECASE)
_LINEAR = re.compile(r"^solve\s+(.+?)\s+for\s+([A-Za-z])\s*$", re.IGNORECASE)
_POLYNOMIAL_VALUE = re.compile(
    r"^let\s+([A-Za-z])\(([A-Za-z])\)\s*=\s*(.+?)\.?\s*what is\s+\1\(\s*(-?\d+)\s*\)$",
    re.IGNORECASE)

_RELATION_WORDS = {
    "=": "eq", "==": "eq", "!=": "ne",
    ">": "gt", "<": "lt", ">=": "ge", "<=": "le",
    "greater than or equal to": "ge",
    "less than or equal to": "le",
    "greater than": "gt",
    "smaller than": "lt",
    "less than": "lt",
    "equal to": "eq",
    "not equal to": "ne",
}
_COMPARISON_WORDS = re.compile(
    r"^(?:does|is)\s+(.+?)\s+(greater than or equal to|less than or equal to|"
    r"greater than|smaller than|less than|not equal to|equal to)\s+(.+?)$", re.IGNORECASE)
_COMPARISON_SYMBOL = re.compile(
    r"^(?:does|is)\s+(.+?)\s*(>=|<=|==|!=|=|>|<)\s*(.+?)$", re.IGNORECASE)
_WHICH_IS = re.compile(r"^which is (bigger|greater|smaller):\s*(.+?)\s+or\s+(.+?)$", re.IGNORECASE)


class AnswerCheckError(ValueError):
    """The question or answer cannot be checked at all."""


def _clean(text: str) -> str:
    """Trim the punctuation a generated question wraps its expression in."""
    value = " ".join(str(text).split())
    while value and value[-1] in "?.!":
        value = value[:-1].rstrip()
    return value


def _exact(text: str) -> Fraction | None:
    """Parse an exact number, or None. Accepts ``3``, ``-3/4``, ``0.5``."""
    if not isinstance(text, str):
        return None
    candidate = text.strip()
    if not candidate or len(candidate) > MAX_ANSWER_CHARS:
        return None
    try:
        return Fraction(candidate)
    except (ValueError, ZeroDivisionError):
        return None


def _boolean(expected: bool, answer: str) -> bool:
    stated = answer.strip().lower()
    if stated in ("true", "yes"):
        return expected is True
    if stated in ("false", "no"):
        return expected is False
    raise AnswerCheckError(f"expected a boolean answer, got {answer!r}")


def _expression_text(question: str) -> str | None:
    text = _clean(question)
    lowered = text.lower()
    for prefix in _EXPRESSION_PREFIXES:
        if lowered.startswith(prefix):
            return text[len(prefix):].strip()
    return text if text else None


# --------------------------------------------------------------------------- #
# checkers: each returns None when the template does not apply
# --------------------------------------------------------------------------- #


def check_expression(question: str, answer: str) -> bool | None:
    """``29 + (53 - -1) - 38`` -> 45, by exact polynomial equality."""
    expression = _expression_text(question)
    if not expression or len(expression) > MAX_POLYNOMIAL_CHARS:
        return None
    if "=" in expression:
        return None
    if not any(character in expression for character in "+-*/^()"):
        return None
    if _exact(answer) is None:
        # A symbolic answer is fine ("-53*x**2"); an unparseable one is not.
        try:
            axioms.parse_expression(answer)
        except (axioms.AxiomError, ValueError):
            return None
    try:
        return axioms.equivalent(expression, answer) is True
    except axioms.AxiomError:
        return None


def check_division(question: str, answer: str) -> bool | None:
    match = _DIVISION.match(_clean(question))
    if not match:
        return None
    numerator, denominator = (int(part) for part in match.groups())
    if denominator == 0:
        raise AnswerCheckError("division by zero in a question is not a question")
    expected = _exact(answer)
    if expected is None:
        return None
    return Fraction(numerator, denominator) == expected


def check_remainder(question: str, answer: str) -> bool | None:
    match = _REMAINDER.match(_clean(question))
    if not match:
        return None
    dividend, divisor = (int(part) for part in match.groups())
    if divisor == 0:
        raise AnswerCheckError("remainder by zero is not a question")
    expected = _exact(answer)
    if expected is None:
        return None
    # Python's % is the floor remainder, which is what a dividend/divisor pair
    # means even when the dividend is negative.
    return Fraction(dividend % divisor) == expected


def check_gcd(question: str, answer: str) -> bool | None:
    match = _GCD.match(_clean(question))
    if not match:
        return None
    left, right = (int(part) for part in match.groups())
    expected = _exact(answer)
    if expected is None:
        return None
    return Fraction(math.gcd(left, right)) == expected


def check_lcm(question: str, answer: str) -> bool | None:
    match = _LCM.match(_clean(question))
    if not match:
        return None
    _, first_denominator, _, second_denominator = (int(part) for part in match.groups())
    if not first_denominator or not second_denominator:
        return None
    expected = _exact(answer)
    if expected is None:
        return None
    least = first_denominator * second_denominator // math.gcd(first_denominator, second_denominator)
    return Fraction(least) == expected


def check_multiple(question: str, answer: str) -> bool | None:
    match = _MULTIPLE.match(_clean(question))
    if not match:
        return None
    subject, relation, other = int(match.group(1)), match.group(2).lower(), int(match.group(3))
    if not other:
        return None
    # "16 is a multiple of 8"  -> 16 % 8 == 0
    # "16 is a factor of 39094576" -> 39094576 % 16 == 0  (operands swap)
    divides = subject % other == 0 if relation == "multiple" else other % subject == 0
    return _boolean(divides, answer)


def check_linear_equation(question: str, answer: str) -> bool | None:
    match = _LINEAR.match(_clean(question))
    if not match:
        return None
    equation = match.group(1)
    expected = _exact(answer)
    if expected is None:
        return None
    try:
        solution = axioms.solve_linear(equation)
    except axioms.AxiomError:
        return None
    if solution["kind"] != "unique":
        raise AnswerCheckError("a linear question whose equation has no unique solution")
    return solution["value"] == expected


def _compare(left: Fraction, right: Fraction, relation: str) -> bool:
    return {
        "eq": left == right,
        "ne": left != right,
        "gt": left > right,
        "lt": left < right,
        "ge": left >= right,
        "le": left <= right,
    }[relation]


def check_comparison(question: str, answer: str) -> bool | None:
    """``Is 11041/3 > -8979?`` -> True; ``Which is bigger: A or B?`` -> that one."""
    text = _clean(question)

    which = _WHICH_IS.match(text)
    if which:
        _, first, second = which.groups()
        left, right = _exact(_clean(first)), _exact(_clean(second))
        if left is None or right is None:
            return None
        stated = _exact(answer)
        if stated is None:
            return None
        wanted = min(left, right) if which.group(1).lower() == "smaller" else max(left, right)
        return stated == wanted

    symbolic = _COMPARISON_SYMBOL.match(text)
    if symbolic:
        first, symbol, second = symbolic.groups()
        left, right = _exact(_clean(first)), _exact(_clean(second))
        if left is None or right is None:
            return None
        return _boolean(_compare(left, right, _RELATION_WORDS[symbol]), answer)

    worded = _COMPARISON_WORDS.match(text)
    if worded:
        first, words, second = worded.groups()
        left, right = _exact(_clean(first)), _exact(_clean(second))
        if left is None or right is None:
            return None
        return _boolean(_compare(left, right, _RELATION_WORDS[words.lower()]), answer)
    return None


def _polynomial_value(text: str, variable: str, value: int) -> Fraction:
    polynomial = axioms.canonical(text)
    total = Fraction(0)
    for monomial, coefficient in polynomial.items():
        power = 0
        for name, exponent in monomial:
            if name != variable:
                raise axioms.AxiomError(
                    f"the expression mentions {name!r}, not just {variable!r}")
            power += exponent
        total += coefficient * Fraction(value) ** power
    return total


def check_polynomial_evaluation(question: str, answer: str) -> bool | None:
    """``Let q(t) = -t**2 - 276704*t - 1383576. What is q(-5)?`` -> -81."""
    match = _POLYNOMIAL_VALUE.match(_clean(question))
    if not match:
        return None
    _, variable, body, point = match.groups()
    expected = _exact(answer)
    if expected is None or len(body) > MAX_POLYNOMIAL_CHARS:
        return None
    try:
        value = _polynomial_value(body, variable, int(point))
    except axioms.AxiomError:
        return None
    return value == expected


CHECKERS: dict[str, object] = {
    "division": check_division,
    "remainder": check_remainder,
    "greatest_common_divisor": check_gcd,
    "least_common_denominator": check_lcm,
    "multiples_and_factors": check_multiple,
    "linear_equation": check_linear_equation,
    "comparison": check_comparison,
    "polynomial_evaluation": check_polynomial_evaluation,
    # Last: it matches the widest template, so the specific checkers get first shot.
    "expression_evaluation": check_expression,
}


def identify_and_check(question: object, answer: object) -> dict:
    """Try every checker in order; return the first verdict, or a refusal.

    ``verified`` is ``True`` only when a checker recomputed the stated answer and
    agreed. A disagreement is ``verified: False`` - wrong, not merely unchecked -
    and a question no checker understands is ``checked: False``.
    """
    if not isinstance(question, str) or not isinstance(answer, str):
        raise AnswerCheckError("a question and its answer must be strings")
    if not question.strip() or not answer.strip():
        return {"checked": False, "checker": None, "verified": None,
                "reason": "empty question or answer"}
    if len(question) > MAX_QUESTION_CHARS or len(answer) > MAX_ANSWER_CHARS:
        return {"checked": False, "checker": None, "verified": None,
                "reason": "question or answer exceeds the checking budget"}
    for name, checker in CHECKERS.items():
        try:
            outcome = checker(question, answer)
        except AnswerCheckError as exc:
            return {"checked": True, "checker": name, "verified": False,
                    "reason": str(exc)}
        except (axioms.AxiomError, ValueError, ZeroDivisionError, OverflowError) as exc:
            return {"checked": False, "checker": None, "verified": None,
                    "reason": f"unparseable: {type(exc).__name__}: {exc}"}
        if outcome is None:
            continue
        return {"checked": True, "checker": name, "verified": bool(outcome),
                "reason": "recomputed and agreed" if outcome else "recomputed and disagreed"}
    return {"checked": False, "checker": None, "verified": None,
            "reason": "no checker recognises this question"}


def main(argv: list[str] | None = None) -> int:
    """Check one question/answer pair from the command line."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="Recompute an answer from its question, or refuse to.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--answer", required=True)
    args = parser.parse_args(argv)
    try:
        verdict = identify_and_check(args.question, args.answer)
    except AnswerCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2))
    if verdict["verified"] is True:
        return 0
    return 1 if verdict["checked"] else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
