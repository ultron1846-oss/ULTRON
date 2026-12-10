"""Recompute an answer from the question alone — or say that it cannot be done.

Imported maths is only worth having if the answer can be re-derived here, on this
machine, from the question text. "The dataset says 45" is not evidence; "29 +
(53 - -1) - 38 is 45, exactly, and here is the substitution" is.

Twenty-six question templates are understood:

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
``linear_system``                    ``Solve 5*j - 155 = 2*n, -3*j = 28*n - 188 for n``
``comparison``                       ``Is 11041/3 > -8979?`` = True
``polynomial_evaluation``            ``Let q(t) = -t**2 - 276704*t - 1383576. q(-5)``
``derivative``                       ``third derivative of 4*l**3*x**5 wrt x``
``named_coefficient``                ``Rearrange 220 - 4388*d to g*d + p and give g``
``place_value``                      ``tens digit of 1616451`` = 5
``rounding``                         ``-605 rounded to the nearest ten`` = -610
``base_conversion``                  ``300313 (base 4) to base 9`` = 4254
``base_arithmetic``                  ``In base 13, what is -80515 + 1?``
``prime_factorisation``              ``prime factors of 24040980`` = 2, 3, 5, 23, 5807
``sorting``                          ``Sort 5, 1/6, -1/3 in descending order``
``kth_biggest``                      ``fourth smallest value in -4, 0.1, -2/21?``
``closest_value``                    ``nearest to -39 in 0.8, -67, -2/9`` = -67
``sequence_next_term``               ``next term in 207, 208, 209`` = 210
``sequence_nth_term``                ``the x'th term of 431116, 862225, 1293338``
``integer_root``                     ``10705430 to the power of 1/8, nearest integer``
``clock_time``                       ``466 minutes after 4:59 AM`` = 12:45 PM
``unit_conversion``                  ``milligrams in 29/2 of a gram`` = 14500
``sampling_without_replacement``     ``prob of sequence wr from wwhhdhrh`` = 1/28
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


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}

# Place names -> power of ten. Used by place-value and rounding questions.
_PLACES = {
    "units": 0, "ones": 0, "tens": 1, "hundreds": 2, "thousands": 3,
    "ten thousands": 4, "hundred thousands": 5, "millions": 6,
    "ten millions": 7, "hundred millions": 8, "billions": 9,
    "ten billions": 10, "hundred billions": 11, "trillions": 12,
}

_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}

_BASE_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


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


_BARE_NUMERIC = re.compile(r"^[+-]?\s*(?:\d+(?:\.\d*)?|\.\d+)$")


def check_expression(question: str, answer: str) -> bool | None:
    """``29 + (53 - -1) - 38`` -> 45, by exact polynomial equality."""
    expression = _expression_text(question)
    if not expression or len(expression) > MAX_POLYNOMIAL_CHARS:
        return None
    if "=" in expression:
        return None
    if not any(character in expression for character in "+-*/^()"):
        return None
    has_variable = any(character.isalpha() for character in expression)
    if _exact(answer) is None:
        # A symbolic answer is fine ("-53*x**2"); an unparseable one is not.
        try:
            axioms.parse_expression(answer)
        except (axioms.AxiomError, ValueError):
            return None
        if not has_variable:
            # A variable-free prompt expects an evaluated numeric value, not an
            # echo like "2 + 3" or an unevaluated substitute like "1 + 4".
            try:
                axioms.canonical(expression)
            except (axioms.AxiomError, ValueError, ZeroDivisionError, OverflowError):
                return None
            return False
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


# --------------------------------------------------------------------------- #
# positional notation, rounding, factorisation, ordering
# --------------------------------------------------------------------------- #


def _parse_int(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    candidate = text.strip().replace(",", "")
    if not re.fullmatch(r"-?\d+", candidate):
        return None
    return int(candidate)


def _int_in_base(value: int, base: int) -> str:
    if not 2 <= base <= 36:
        raise AnswerCheckError(f"base {base} is outside 2..36")
    if value == 0:
        return "0"
    negative = value < 0
    value = abs(value)
    digits = []
    while value:
        value, remainder = divmod(value, base)
        digits.append(_BASE_DIGITS[remainder])
    return ("-" if negative else "") + "".join(reversed(digits))


def _int_from_base(text: str, base: int) -> int:
    if not 2 <= base <= 36:
        raise AnswerCheckError(f"base {base} is outside 2..36")
    candidate = text.strip().lower()
    negative = candidate.startswith("-")
    if negative:
        candidate = candidate[1:]
    if not candidate:
        raise AnswerCheckError("empty numeral")
    value = 0
    for character in candidate:
        digit = _BASE_DIGITS.find(character)
        if digit < 0 or digit >= base:
            raise AnswerCheckError(f"{character!r} is not a base-{base} digit")
        value = value * base + digit
    return -value if negative else value


def _round_half_up(value: Fraction, step: Fraction) -> Fraction:
    """Round to a multiple of ``step``, exact halves going *away from zero*.

    ``-605`` to the nearest ten is ``-610`` (not ``-600``): the tie breaks away
    from zero, which is what upstream's rounding does and what "nearest" means
    when both neighbours are equally near.
    """
    sign = -1 if value < 0 else 1
    scaled = abs(value) / step
    floor = scaled.numerator // scaled.denominator
    if scaled - floor >= Fraction(1, 2):
        floor += 1
    return sign * floor * step


def check_place_value(question: str, answer: str) -> bool | None:
    """``What is the tens digit of 1616451?`` -> 5."""
    text = _clean(question).lower()
    match = re.match(
        r"^what is the ([a-z ]+?) digit of (-?\d+)$", text)
    if not match:
        return None
    place_name, numeral = match.group(1).strip(), int(match.group(2))
    expected = _parse_int(answer)
    if expected is None:
        return None
    if place_name in _PLACES:
        power = _PLACES[place_name]
    else:
        raise AnswerCheckError(f"unknown place name {place_name!r}")
    if numeral < 0:
        raise AnswerCheckError("place-value questions about negative numbers are refused")
    return (numeral // 10 ** power) % 10 == expected


def check_rounding(question: str, answer: str) -> bool | None:
    """``745939 rounded to the nearest one hundred thousand`` -> 700000."""
    text = _clean(question)
    expected = _exact(answer)
    if expected is None:
        return None

    decimals = re.match(
        r"^(?:what is |round )?(-?[\d.]+) (?:rounded )?to (\w+) (?:decimal places?|dps?)$",
        text, re.IGNORECASE)
    if decimals:
        value = _exact(decimals.group(1))
        if value is None:
            return None
        places = _number_from_word(decimals.group(2))
        if places is None or not 0 <= places <= 8:
            raise AnswerCheckError(f"unknown decimal place count {decimals.group(2)!r}")
        return _round_half_up(value, Fraction(1, 10 ** places)) == expected

    nearest = re.match(
        r"^(?:what is |round )?(-?[\d.]+)(?: rounded)? to the nearest ([a-z ]+|\d+)$",
        text, re.IGNORECASE)
    if not nearest:
        return None
    value = _exact(nearest.group(1))
    if value is None:
        return None
    step = _rounding_step(nearest.group(2))
    return _round_half_up(value, step) == expected


def _rounding_step(target: str) -> Fraction:
    """``one hundred thousand`` -> 100000; ``10`` -> 10; ``whole number`` -> 1."""
    words = target.strip().lower().split()
    if words and words[0] in ("one", "1"):
        words = words[1:]
    phrase = " ".join(words)
    if re.fullmatch(r"\d+", phrase):
        return Fraction(int(phrase))
    if phrase in ("integer", "whole number", "whole"):
        return Fraction(1)
    for candidate in (phrase, phrase + "s"):
        if candidate in _PLACES:
            return Fraction(10 ** _PLACES[candidate])
    raise AnswerCheckError(f"unknown rounding target {target!r}")


def _number_from_word(word: str) -> int | None:
    word = word.strip().lower()
    if word in _NUMBER_WORDS:
        return _NUMBER_WORDS[word]
    if re.fullmatch(r"\d+", word):
        return int(word)
    return None


_BASE_CONVERSION = re.compile(
    r"^(?:convert\s+)?(-?[0-9a-z]+)\s*\(base\s*(\d+)\)\s*(?:to|in)\s*base\s*(\d+)$",
    re.IGNORECASE)


def check_base_conversion(question: str, answer: str) -> bool | None:
    """``300313 (base 4) to base 9`` -> 4254."""
    text = re.sub(r"^what is\s+", "", _clean(question), flags=re.IGNORECASE)
    match = _BASE_CONVERSION.match(text)
    if not match:
        return None
    numeral, source_base, target_base = match.group(1), int(match.group(2)), int(match.group(3))
    value = _int_from_base(numeral, source_base)
    return _int_in_base(value, target_base) == answer.strip().lower().lstrip("+")


_ADD_IN_BASE = re.compile(
    r"^in base\s*(\d+),\s*what is\s+(-?[0-9a-z]+(?:\s*[-+]\s*-?[0-9a-z]+)*)$",
    re.IGNORECASE)


def check_base_arithmetic(question: str, answer: str) -> bool | None:
    """``In base 13, what is -80515 + 1?`` -> -80514 (in base 13)."""
    match = _ADD_IN_BASE.match(_clean(question))
    if not match:
        return None
    base, expression = int(match.group(1)), match.group(2)
    # "5 + -3" and "5 - -3" are the same shapes upstream emits.
    while True:
        tidied = re.sub(r"\+\s*-", "- ", expression)
        tidied = re.sub(r"-\s*-", "+ ", tidied)
        tidied = re.sub(r"-\s*\+", "- ", tidied)
        if tidied == expression:
            break
        expression = tidied
    total = 0
    for sign, numeral in re.findall(r"([-+])?\s*([0-9a-z]+)", expression):
        value = _int_from_base(numeral, base)
        total += -value if sign == "-" else value
    return _int_in_base(total, base) == answer.strip().lower()


_PRIME_FACTORS = re.compile(
    r"^(?:what are|list|write down) the prime factors of\s+(\d+)$", re.IGNORECASE)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def check_prime_factorisation(question: str, answer: str) -> bool | None:
    """``What are the prime factors of 24040980?`` -> ``2, 3, 5, 23, 5807``."""
    match = _PRIME_FACTORS.match(_clean(question))
    if not match:
        return None
    subject = int(match.group(1))
    if subject < 2:
        return None
    if subject > _MAX_FACTORISED:
        raise AnswerCheckError(f"{subject} is too large to factorise here")
    claimed = [_parse_int(part) for part in answer.replace(",", " ").split()]
    if not claimed or any(item is None for item in claimed):
        return None
    return claimed == _distinct_prime_divisors(subject)


_MAX_FACTORISED = 10 ** 12


def _distinct_prime_divisors(value: int) -> list[int]:
    """The sorted set of primes dividing ``value`` -- upstream lists these, not a factorisation."""
    divisors: list[int] = []
    remainder = value
    if remainder % 2 == 0:
        divisors.append(2)
        while remainder % 2 == 0:
            remainder //= 2
    divisor = 3
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            divisors.append(divisor)
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 2
    if remainder > 1:
        divisors.append(remainder)
    return divisors


def _number_list(text: str) -> list[Fraction] | None:
    parts = [part for part in re.split(r",\s*|\s+and\s+", _clean(text)) if part.strip()]
    values = [_exact(part) for part in parts]
    if not parts or any(value is None for value in values):
        return None
    return values


_SORT = re.compile(
    r"^(?:sort|put|order)\s+(.+?)(?:\s+in\s+(ascending|descending|increasing|decreasing)\s+order)?$",
    re.IGNORECASE)


def check_sorting(question: str, answer: str) -> bool | None:
    """``Sort 5, 1/6, -1/3 in descending order.`` -> ``5, 1/6, -1/3``."""
    match = _SORT.match(_clean(question))
    if not match:
        return None
    values = _number_list(match.group(1))
    claimed = _number_list(answer)
    if values is None or claimed is None or len(values) != len(claimed):
        return None
    descending = (match.group(2) or "ascending").lower() in ("descending", "decreasing")
    return claimed == sorted(values, reverse=descending)


_OPTIONS = re.compile(r"\(([a-z])\)\s*([^()]+?)(?=\s*\([a-z]\)|$)")


def _option_list(text: str) -> dict[str, Fraction] | None:
    options: dict[str, Fraction] = {}
    for letter, body in _OPTIONS.findall(text):
        value = _exact(_clean(body))
        if value is None:
            return None
        options[letter] = value
    return options or None


_KTH = re.compile(
    r"^which is the (?:(\w+)\s+)?(biggest|largest|smallest) value\??\s*(.*)$", re.IGNORECASE)


_KTH_LIST = re.compile(
    r"^what is the (?:(\w+)\s+)?(biggest|largest|smallest) value in\s+(.+)$", re.IGNORECASE)


def check_kth_biggest(question: str, answer: str) -> bool | None:
    """``Which is the third biggest value? (a) 0 (b) 1/6 ...`` -> ``c``.

    Also ``What is the fourth smallest value in -4, 0.1, ...?`` -> the value.
    """
    text = _clean(question)
    listed = _KTH_LIST.match(text)
    if listed:
        ordinal_word, direction, body = listed.group(1), listed.group(2).lower(), listed.group(3)
        values = _number_list(body)
        claimed = _exact(answer)
        if values is None or claimed is None:
            return None
        rank = 1 if not ordinal_word else _ORDINALS.get(ordinal_word.lower())
        if rank is None:
            raise AnswerCheckError(f"unknown ordinal {ordinal_word!r}")
        if not 1 <= rank <= len(values):
            raise AnswerCheckError("ordinal is outside the list")
        ordered = sorted(values, reverse=direction in ("biggest", "largest"))
        return claimed == ordered[rank - 1]

    match = _KTH.match(text)
    if not match:
        return None
    ordinal_word, direction, body = match.group(1), match.group(2).lower(), match.group(3)
    options = _option_list(body)
    if not options:
        return None
    rank = 1 if not ordinal_word else _ORDINALS.get(ordinal_word.lower())
    if rank is None:
        raise AnswerCheckError(f"unknown ordinal {ordinal_word!r}")
    if not 1 <= rank <= len(options):
        raise AnswerCheckError("ordinal is outside the option list")
    ordered = sorted(options.items(), key=lambda item: item[1], reverse=direction in ("biggest", "largest"))
    chosen = ordered[rank - 1][0]
    return answer.strip().lower() == chosen


_CLOSEST_LETTERS = re.compile(r"^which is the (?:closest|nearest) to\s+(.+)$", re.IGNORECASE)
_CLOSEST_LIST = re.compile(
    r"^what is the (?:closest|nearest) to\s+(.+?)\s+in\s+(.+)$", re.IGNORECASE)


def check_closest(question: str, answer: str) -> bool | None:
    """``Which is the closest to 28? (a) ...`` and ``nearest to -39 in 0.8, -67``."""
    text = _clean(question)

    with_letters = _CLOSEST_LETTERS.match(text)
    if with_letters:
        target_text, _, listing_text = with_letters.group(1).partition("?")
        target = _exact(_clean(target_text))
        options = _option_list(listing_text if listing_text.strip() else with_letters.group(1))
        if target is None or not options:
            return None
        best = min(options.items(), key=lambda item: (abs(item[1] - target), item[0]))
        return answer.strip().lower() == best[0]

    listing = _CLOSEST_LIST.match(text)
    if listing:
        target = _exact(_clean(listing.group(1)))
        values = _number_list(listing.group(2))
        claimed = _exact(answer)
        if target is None or values is None or claimed is None:
            return None
        best = min(values, key=lambda value: abs(value - target))
        return claimed == best
    return None


# --------------------------------------------------------------------------- #
# calculus, sequences, roots, clock arithmetic
# --------------------------------------------------------------------------- #


_DERIVATIVE = re.compile(
    r"^(?:what is |find |calculate |differentiate )?(?:the )?(?:(\w+) )?derivative of (.+?)"
    r"(?: (?:with respect to|wrt|w\.r\.t\.?) ([a-z]))?$",
    re.IGNORECASE)
_DIFFERENTIATE = re.compile(
    r"^differentiate (.+?) (?:with respect to|wrt|w\.r\.t\.?) ([a-z])$", re.IGNORECASE)


def check_derivative(question: str, answer: str) -> bool | None:
    """``What is the third derivative of 4*l**3*x**5 - ... wrt x?`` -> that derivative."""
    text = _clean(question)
    direct = _DIFFERENTIATE.match(text)
    match = _DERIVATIVE.match(text)
    if not direct and not match:
        return None
    if direct:
        order_word, body, variable = None, direct.group(1), direct.group(2).lower()
    else:
        order_word, body, variable = match.group(1), match.group(2), match.group(3)
        variable = variable.lower() if variable else None
    order = 1 if not order_word else _ORDINALS.get(order_word.lower())
    if order is None:
        raise AnswerCheckError(f"unknown derivative order {order_word!r}")
    if len(body) > MAX_POLYNOMIAL_CHARS or len(answer) > MAX_POLYNOMIAL_CHARS:
        return None
    try:
        if variable is None:
            # No "wrt": only a single-variable expression names its variable.
            variables = {name for monomial in axioms.canonical(body) for name, _ in monomial}
            if len(variables) != 1:
                return None
            variable = variables.pop()
        return axioms.differentiate(body, variable, order) == axioms.canonical(answer)
    except (axioms.AxiomError, ValueError):
        return None


_NEXT_TERM = re.compile(
    r"^(?:what is the next term in|what comes next:?|what is next in)\s+(.+)$", re.IGNORECASE)


def _extrapolate(terms: list[Fraction]) -> Fraction:
    """One step past the end of the unique polynomial through ``terms`` (Newton forward)."""
    row = list(terms)
    order = len(row) - 1
    value = row[-1]
    while order:
        row = [row[index + 1] - row[index] for index in range(len(row) - 1)]
        order -= 1
        value += row[-1]
    return value


def check_sequence_next_term(question: str, answer: str) -> bool | None:
    """``What is the next term in 207, 208, 209?`` -> 210."""
    match = _NEXT_TERM.match(_clean(question))
    if not match:
        return None
    terms = _number_list(match.group(1))
    expected = _exact(answer)
    if terms is None or expected is None or len(terms) < 2:
        return None
    return _extrapolate(terms) == expected


_INTEGER_ROOT = re.compile(
    r"^what is (\d+) to the power of 1/(\d+), to the nearest integer$", re.IGNORECASE)
_ROOT_OF = re.compile(
    r"^what is the (\w+) root of (\d+) to the nearest integer$", re.IGNORECASE)


def check_integer_root(question: str, answer: str) -> bool | None:
    """``What is 1502108412 to the power of 1/9, to the nearest integer?`` -> 10.

    Upstream rounds the *real* root (``round(value ** (1 / exponent))``), so the
    nearest integer is measured in the root, not against the radicand.
    """
    text = _clean(question)
    match = _INTEGER_ROOT.match(text)
    if match:
        radicand, degree = int(match.group(1)), int(match.group(2))
    else:
        match = _ROOT_OF.match(text)
        if not match:
            return None
        word = match.group(1).lower()
        degree = 2 if word == "square" else 3 if word == "cube" else _ORDINALS.get(word)
        if degree is None:
            raise AnswerCheckError(f"unknown root degree {word!r}")
        radicand = int(match.group(2))
    claimed = _parse_int(answer)
    if claimed is None or degree < 2 or radicand < 0 or claimed < 0:
        return None
    # floor of the real degree-th root, exactly, then settle the half-way point
    low, high = 0, 1
    while high ** degree <= radicand:
        high *= 2
    while high - low > 1:
        middle = (low + high) // 2
        if middle ** degree <= radicand:
            low = middle
        else:
            high = middle
    # round half up: go to low + 1 when (low + 1/2)**degree <= radicand
    if (2 * low + 1) ** degree <= (2 ** degree) * radicand:
        low += 1
    return claimed == low


_CLOCK = r"(\d{1,2}):(\d{2}) (AM|PM)"
_TIME_AFTER = re.compile(rf"^what is (\d+) minutes (after|before) {_CLOCK}$", re.IGNORECASE)
_TIME_BETWEEN = re.compile(rf"^how many minutes are there between {_CLOCK} and {_CLOCK}$", re.IGNORECASE)


def _clock_minutes(hour: str, minute: str, meridiem: str) -> int:
    hours = int(hour) % 12
    if meridiem.upper() == "PM":
        hours += 12
    return hours * 60 + int(minute)


def _clock_text(minutes: int) -> str:
    minutes %= 24 * 60
    hour24, minute = divmod(minutes, 60)
    meridiem = "AM" if hour24 < 12 else "PM"
    return f"{(hour24 - 1) % 12 + 1}:{minute:02} {meridiem}"


def check_clock_time(question: str, answer: str) -> bool | None:
    """``What is 466 minutes after 4:59 AM?`` -> ``12:45 PM``."""
    text = _clean(question)

    between = _TIME_BETWEEN.match(text)
    if between:
        start = _clock_minutes(*between.group(1, 2, 3))
        end = _clock_minutes(*between.group(4, 5, 6))
        expected = _parse_int(answer)
        if expected is None:
            return None
        return (end - start) % (24 * 60) == expected

    shifted = _TIME_AFTER.match(text)
    if not shifted:
        return None
    duration, direction = int(shifted.group(1)), shifted.group(2).lower()
    clock = _clock_minutes(*shifted.group(3, 4, 5))
    target = clock + duration if direction == "after" else clock - duration
    return _clock_text(target) == " ".join(answer.split()).upper()


# --------------------------------------------------------------------------- #
# sampling without replacement
# --------------------------------------------------------------------------- #


_PICKED = re.compile(
    r"^(?:when |calculate )?(\w+) letters? picked without replacement from (.+)$", re.IGNORECASE)
_EVENT_WORDS = r"(?:what is|give|calculate) prob of (.+)$"
_SEQUENCE_EVENT = re.compile(r"^sequence ([a-z]+)$", re.IGNORECASE)
_LEVEL_SET_EVENT = re.compile(r"^picking (.+)$", re.IGNORECASE)
_LEVEL_TERM = re.compile(r"^(\d+) ([a-z])$")
_BRACED_POOL = re.compile(r"^\{([a-z]: \d+(?:, [a-z]: \d+)*)\}$")


def _letter_pool(text: str) -> dict[str, int] | None:
    """``{l: 12, n: 3}`` or ``wwhhdhrh`` -> counts."""
    body = text.strip()
    braced = _BRACED_POOL.match(body)
    if braced:
        counts: dict[str, int] = {}
        for entry in braced.group(1).split(", "):
            letter, _, number = entry.partition(": ")
            counts[letter] = int(number)
        return counts
    if body and all(character.isalpha() for character in body):
        counts = {}
        for letter in body.lower():
            counts[letter] = counts.get(letter, 0) + 1
        return counts
    return None


def _level_terms(text: str) -> dict[str, int] | None:
    """"1 t, 1 v and 1 l" -> {"t": 1, "v": 1, "l": 1}."""
    terms: dict[str, int] = {}
    for chunk in re.split(r",\s*|\s+and\s+", text.strip()):
        match = _LEVEL_TERM.match(chunk.strip())
        if not match:
            return None
        letter = match.group(2)
        terms[letter] = terms.get(letter, 0) + int(match.group(1))
    return terms or None


def check_sampling_without_replacement(question: str, answer: str) -> bool | None:
    """``Two letters picked without replacement from wwhhdhrh. What is prob of sequence wr?``."""
    text = _clean(question)
    event_text, _, description = text.partition(" when ") if " when " in text else (None, None, None)
    if description is None:
        head, _, rest = text.partition(". ")
        if not rest:
            return None
        description, event_text = head, rest
    picked = _PICKED.match(description.strip())
    if not picked:
        return None
    event = re.match(_EVENT_WORDS, event_text.strip(), re.IGNORECASE)
    if not event:
        return None
    pool = _letter_pool(picked.group(2))
    samples = _number_from_word(picked.group(1))
    expected = _exact(answer)
    if pool is None or samples is None or expected is None:
        return None
    total = sum(pool.values())

    sequence = _SEQUENCE_EVENT.match(event.group(1))
    if sequence:
        letters = sequence.group(1).lower()
        if len(letters) != samples:
            raise AnswerCheckError("the sequence length and the sample count disagree")
        remaining = dict(pool)
        left = total
        probability = Fraction(1)
        for letter in letters:
            if remaining.get(letter, 0) <= 0 or left <= 0:
                return expected == 0
            probability *= Fraction(remaining[letter], left)
            remaining[letter] -= 1
            left -= 1
        return probability == expected

    level = _LEVEL_SET_EVENT.match(event.group(1))
    if level:
        wanted = _level_terms(level.group(1))
        if wanted is None or sum(wanted.values()) != samples:
            return None
        if any(count > pool.get(letter, 0) for letter, count in wanted.items()):
            return expected == 0
        combinations = Fraction(1)
        for letter, count in wanted.items():
            combinations *= math.comb(pool[letter], count)
        return combinations / math.comb(total, samples) == expected
    return None


# --------------------------------------------------------------------------- #
# sequences as polynomials, named coefficients, two-equation systems, units
# --------------------------------------------------------------------------- #


_NTH_TERM = re.compile(r"^what is the ([a-z])'th term of\s+(.+)$", re.IGNORECASE)


def check_sequence_nth_term(question: str, answer: str) -> bool | None:
    """``What is the x'th term of 431116, 862225, 1293338?`` -> ``2*x**2 + 431103*x``.

    The claimed polynomial is accepted only when it is the *unique* polynomial of
    degree ``len(terms) - 2`` through the given terms, which is what a term of a
    sequence means.
    """
    match = _NTH_TERM.match(_clean(question))
    if not match:
        return None
    variable, body = match.group(1).lower(), match.group(2)
    terms = _number_list(body)
    if terms is None or len(terms) < 2 or len(answer) > MAX_POLYNOMIAL_CHARS:
        return None
    try:
        claimed = axioms.canonical(answer)
    except (axioms.AxiomError, ValueError):
        return None
    degree = 0
    for monomial in claimed:
        power = sum(exponent for name, exponent in monomial)
        if any(name != variable for name, _ in monomial):
            return None
        degree = max(degree, power)
    if degree > len(terms) - 2:
        return None
    for index, term in enumerate(terms, start=1):
        total = Fraction(0)
        for monomial, coefficient in claimed.items():
            power = sum(exponent for _, exponent in monomial)
            total += coefficient * Fraction(index) ** power
        if total != term:
            return False
    return True


_GIVE = re.compile(r"^(.+?)\s+and give ([a-z])$", re.IGNORECASE)
_FORM_WORDS = (" in the form ", " to the form ", " as ", " to ")


def check_named_coefficient(question: str, answer: str) -> bool | None:
    """``Rearrange 220 - 4388*d - 430 + 210 to g*d + p and give g.`` -> -4388."""
    text = _clean(question)
    given = _GIVE.match(text)
    if not given:
        return None
    body, wanted = given.group(1), given.group(2).lower()
    for words in _FORM_WORDS:
        if words in body:
            expression, _, form = body.partition(words)
            break
    else:
        return None
    expression = re.sub(r"^(?:rearrange|express)\s+", "", expression, flags=re.IGNORECASE)
    expected = _exact(answer)
    if expected is None or len(expression) > MAX_POLYNOMIAL_CHARS:
        return None
    try:
        polynomial = axioms.canonical(expression)
    except (axioms.AxiomError, ValueError):
        return None
    for piece in form.split(" + "):
        try:
            shape = axioms.canonical(piece.strip())
        except (axioms.AxiomError, ValueError):
            return None
        letters = {(name, exponent) for monomial in shape for name, exponent in monomial}
        names = {name for name, _ in letters}
        if wanted not in names:
            continue
        if len(names) == 1:
            monomial: tuple = ()
        elif len(names) == 2:
            monomial = tuple(sorted((name, exponent) for name, exponent in letters if name != wanted))
        else:
            return None
        return polynomial.get(monomial, Fraction(0)) == expected
    return None


_SOLVE_PAIR = re.compile(r"^solve (.+?)\s*,\s*(.+?) for ([a-z])$", re.IGNORECASE)


def _linear_form(equation: str) -> dict[str, Fraction]:
    """``5*j - 155 = 2*n`` -> {"j": 5, "n": -2, "": -155}."""
    if equation.count("=") != 1:
        raise axioms.AxiomError("expected one equals sign")
    left, right = equation.split("=")
    polynomial = axioms.canonical(f"({left}) - ({right})")
    coefficients: dict[str, Fraction] = {}
    for monomial, coefficient in polynomial.items():
        if len(monomial) > 1:
            raise axioms.AxiomError("not linear in one variable")
        if monomial:
            name, exponent = monomial[0]
            if exponent != 1:
                raise axioms.AxiomError("not linear")
            coefficients[name] = coefficient
        else:
            coefficients[""] = coefficient
    return coefficients


def check_linear_system(question: str, answer: str) -> bool | None:
    """``Solve 5*j - 155 = 2*n, -3*j = 28*n - 438 + 199 for n.`` -> 5."""
    match = _SOLVE_PAIR.match(_clean(question))
    if not match:
        return None
    first, second, wanted = match.group(1), match.group(2), match.group(3).lower()
    expected = _exact(answer)
    if expected is None:
        return None
    try:
        left, right = _linear_form(first), _linear_form(second)
    except (axioms.AxiomError, ValueError):
        return None
    variables = (set(left) | set(right)) - {""}
    if len(variables) != 2 or wanted not in variables:
        return None
    other = next(iter(variables - {wanted}))
    a1, b1, c1 = left.get(wanted, 0), left.get(other, 0), left.get("", 0)
    a2, b2, c2 = right.get(wanted, 0), right.get(other, 0), right.get("", 0)
    determinant = a1 * b2 - a2 * b1
    if determinant == 0:
        return None
    # Solve a1*x + b1*y + c1 = 0  and  a2*x + b2*y + c2 = 0 exactly (Cramer).
    value = Fraction(b1 * c2 - b2 * c1, determinant)
    return value == expected


# SI definitions, expressed as multiples of each dimension's base unit.
_UNIT_SCALE = {
    "metre": {"metre": 1, "kilometre": 1000, "centimetre": Fraction(1, 100),
              "millimetre": Fraction(1, 1000), "micrometre": Fraction(1, 10 ** 6),
              "nanometre": Fraction(1, 10 ** 9)},
    "time": {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800,
             "millisecond": Fraction(1, 10 ** 3), "microsecond": Fraction(1, 10 ** 6),
             "nanosecond": Fraction(1, 10 ** 9)},
    "calendar": {"year": 1, "decade": 10, "century": 100, "millennium": 1000,
                 "month": Fraction(1, 12)},
    "mass": {"kilogram": 1, "tonne": 1000, "gram": Fraction(1, 10 ** 3),
             "milligram": Fraction(1, 10 ** 6), "microgram": Fraction(1, 10 ** 9),
             "nanogram": Fraction(1, 10 ** 12)},
    "volume": {"litre": 1, "millilitre": Fraction(1, 1000)},
}

_UNIT_ALIASES = {"meter": "metre", "kilometer": "kilometre", "centimeter": "centimetre",
                 "millimeter": "millimetre", "micrometer": "micrometre",
                 "nanometer": "nanometre", "liter": "litre", "milliliter": "millilitre",
                 "m": "metre", "km": "kilometre", "cm": "centimetre", "mm": "millimetre",
                 "um": "micrometre", "nm": "nanometre", "s": "second", "ms": "millisecond",
                 "us": "microsecond", "ns": "nanosecond", "kg": "kilogram", "t": "tonne",
                 "g": "gram", "mg": "milligram", "ug": "microgram", "ng": "nanogram",
                 "l": "litre", "ml": "millilitre"}


def _unit(name: str) -> tuple[str, Fraction] | None:
    """``milligrams`` -> ("mass", 1/1000)."""
    word = name.strip().lower().rstrip(".")
    if word.endswith("ies"):
        word = word[:-3] + "y"
    elif word.endswith("ia"):
        word = word[:-2] + "ium"
    elif word.endswith("s") and word not in ("s", "ms", "us", "ns"):
        word = word[:-1]
    word = _UNIT_ALIASES.get(word, word)
    for dimension, units in _UNIT_SCALE.items():
        if word in units:
            return dimension, units[word]
    return None


_DENOMINATORS = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4,
                 "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5,
                 "sixth": 6, "sixths": 6, "seventh": 7, "sevenths": 7, "eighth": 8,
                 "eighths": 8, "ninth": 9, "ninths": 9, "tenth": 10, "tenths": 10,
                 "hundredth": 100, "hundredths": 100, "thousandth": 1000,
                 "thousandths": 1000}


def _word_value(words: str) -> Fraction | None:
    """``eleven tenths`` -> 11/10; ``three`` -> 3; ``29/2`` -> 29/2."""
    text = words.strip().lower()
    direct = _exact(text)
    if direct is not None:
        return direct
    parts = text.replace("-", " ").split()
    if not parts:
        return None
    denominator = _DENOMINATORS.get(parts[-1])
    numerator_words = parts[:-1] if denominator else parts
    numerator = 0
    for word in numerator_words:
        if word in ("and",):
            continue
        value = _NUMBER_WORDS.get(word)
        if value is None:
            return None
        numerator += value
    if denominator is None:
        return Fraction(numerator) if numerator_words else None
    return Fraction(numerator, denominator)


_CONVERSION_TEMPLATES = (
    re.compile(r"^how many (\w+) are there in (.+)$", re.IGNORECASE),
    re.compile(r"^(?:what is|convert) (.+?)(?: in| to) (\w+)$", re.IGNORECASE),
)


def check_unit_conversion(question: str, answer: str) -> bool | None:
    """``How many milligrams are there in 29/2 of a gram?`` -> 14500."""
    text = _clean(question)
    target_word = amount = None
    first, second = _CONVERSION_TEMPLATES
    match = first.match(text)
    if match:
        target_word, amount = match.group(1), match.group(2)
    else:
        match = second.match(text)
        if not match:
            return None
        amount, target_word = match.group(1), match.group(2)
    expected = _exact(answer)
    if expected is None:
        return None
    source = re.match(
        r"^(.*?)\s*(?:of an?\s+)?(?:of one\s+)?([a-z]+)$", amount.strip(), re.IGNORECASE)
    if not source:
        return None
    number_text, source_word = source.group(1), source.group(2)
    source_unit = _unit(source_word)
    target_unit = _unit(target_word)
    if source_unit is None or target_unit is None:
        return None
    if source_unit[0] != target_unit[0]:
        raise AnswerCheckError(
            f"cannot convert {source_word!r} to {target_word!r}: different dimensions")
    value = _word_value(number_text) if number_text.strip() else None
    if value is None:
        return None
    return value * source_unit[1] / target_unit[1] == expected


CHECKERS: dict[str, object] = {
    "place_value": check_place_value,
    "rounding": check_rounding,
    "base_conversion": check_base_conversion,
    "base_arithmetic": check_base_arithmetic,
    "prime_factorisation": check_prime_factorisation,
    "sorting": check_sorting,
    "kth_biggest": check_kth_biggest,
    "closest_value": check_closest,
    "derivative": check_derivative,
    "sequence_next_term": check_sequence_next_term,
    "integer_root": check_integer_root,
    "clock_time": check_clock_time,
    "sampling_without_replacement": check_sampling_without_replacement,
    "sequence_nth_term": check_sequence_nth_term,
    "named_coefficient": check_named_coefficient,
    "linear_system": check_linear_system,
    "unit_conversion": check_unit_conversion,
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


def expected_answer(question: str) -> str | None:
    """The exact answer to a question the engine can *solve*, not just judge.

    The checkers already recompute this value internally and then discard it after one
    comparison. Returning it is what turns the engine from a judge into a tool: a caller
    can produce the answer without a model, and a generator can be scored against ground
    truth it did not have to trust.

    Covered so far: expression evaluation, which includes every sum, product, difference
    and quotient written as an expression - the whole family the arithmetic tasks use. The
    other templates still answer ``None`` rather than guess; extending them is the same
    shape of work, not a different idea.
    """
    expression = _expression_text(question)
    if not expression or len(expression) > MAX_POLYNOMIAL_CHARS:
        return None
    if "=" in expression:
        return None
    if not any(character in expression for character in "+-*/^()"):
        return None
    if _BARE_NUMERIC.match(expression):
        return None
    try:
        polynomial = axioms.canonical(expression)
    except (axioms.AxiomError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if any(monomial for monomial in polynomial):
        # A variable survives: this is an expression, not a number to compute.
        return None
    value = polynomial.get((), Fraction(0))
    return (str(value.numerator) if value.denominator == 1
            else f"{value.numerator}/{value.denominator}")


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
