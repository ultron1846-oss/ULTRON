"""Exact answer verification using SymPy plus independent substitution."""
from __future__ import annotations
from fractions import Fraction
import re
from sympy import Eq, Integer, Symbol, solve, simplify, sympify

# Mirrors ultron_core.exact_rational budgets; this package stays standalone.
_MAX_ANSWER_TEXT_CHARS = 2048
_MAX_DECIMAL_EXPONENT = 1024
_MAX_ANSWER_BITS = 4096
_EXPONENT_RE = re.compile(r"[eE]([+-]?\d+)")


def _parse_answer(value) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric answer")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        # Fail closed before conversion: Fraction("1e999999999") does not
        # terminate in reasonable time on caller-supplied answers.
        if len(value) > _MAX_ANSWER_TEXT_CHARS:
            raise ValueError("answer text exceeds 2048 characters")
        exponent = _EXPONENT_RE.search(value)
        if exponent is not None and abs(int(exponent.group(1))) > _MAX_DECIMAL_EXPONENT:
            raise ValueError("answer decimal exponent exceeds 1024")
        result = Fraction(value.strip())
        if (
            abs(result.numerator).bit_length() > _MAX_ANSWER_BITS
            or result.denominator.bit_length() > _MAX_ANSWER_BITS
        ):
            raise ValueError("answer exceeds 4096-bit exact budget")
        return result
    raise ValueError("answer must be int, Fraction, or fraction-form string")

def verify(problem: dict, submitted_answer) -> bool:
    """Accept only when exact symbolic result and independent check agree."""
    try:
        submitted = _parse_answer(submitted_answer)
        expected = _parse_answer(problem["answer"])
        if problem["kind"] == "arithmetic":
            left, op, right = problem["expression"].split()
            a, b = int(left), int(right)
            exact = {"+": Fraction(a+b), "-": Fraction(a-b),
                     "*": Fraction(a*b), "/": Fraction(a, b)}[op]
            sym = sympify(problem["expression"], rational=True)
            sympy_value = Fraction(int(sym.p), int(sym.q)) if hasattr(sym, "p") else Fraction(int(sym), 1)
            return sympy_value == expected == exact == submitted
        if problem["kind"] == "linear":
            a, b, c = (int(problem[k]) for k in ("a", "b", "c"))
            x = Symbol("x")
            roots = solve(Eq(Integer(a)*x + Integer(b), Integer(c)), x)
            if len(roots) != 1:
                return False
            root = roots[0]
            if not root.is_Rational:
                return False
            sympy_root = Fraction(int(root.p), int(root.q))
            substitution_ok = Fraction(a)*submitted + Fraction(b) == Fraction(c)
            return sympy_root == expected == submitted and substitution_ok
        return False
    except (KeyError, TypeError, ValueError, ZeroDivisionError, SyntaxError, AttributeError):
        return False
