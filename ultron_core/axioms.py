"""Named axioms, and a checker that says which one a step used.

A small model cannot be given logic by training alone: it can imitate a
derivation without knowing why the step is legal. This module supplies the part
that is actually logic — a fixed set of axioms, an exact decision procedure for
"are these two expressions equivalent", and an attribution of *which* axiom
licenses a rewrite.

Three honest claims, and their limits:

1. **Soundness is decided**, not guessed: two expressions are compared by
   expanding both to a canonical polynomial over exact ``Fraction`` coefficients.
   If the canonical forms differ, the step is wrong, and no axiom is offered.
2. **Attribution is heuristic.** When two expressions are equivalent, the module
   names the axiom(s) whose shape appears in the change. It never invents an
   axiom to justify an invalid step: attribution only runs after equivalence has
   been proven.
3. **Scope is symbolic algebra over '+' '-' '*' '/' and integer exponents.** A
   prose step ("she sold half as many") is reported as unparseable, not as
   valid. That distinction is the point.

Torch-free and pure Python; safe to import from tools and tests.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

# name -> statement. Kept as data so a trace can cite an axiom by name.
AXIOMS: dict[str, str] = {
    "additive_identity": "a + 0 = a",
    "multiplicative_identity": "a * 1 = a",
    "multiplicative_zero": "a * 0 = 0",
    "additive_inverse": "a + (-a) = 0",
    "commutativity_of_addition": "a + b = b + a",
    "commutativity_of_multiplication": "a * b = b * a",
    "associativity_of_addition": "(a + b) + c = a + (b + c)",
    "associativity_of_multiplication": "(a * b) * c = a * (b * c)",
    "distributivity": "a * (b + c) = a * b + a * c",
    "subtraction_as_addition": "a - b = a + (-b)",
    "division_as_multiplication": "a / b = a * (1 / b), b != 0",
    "exponent_expansion": "(a + b)^2 = a^2 + 2ab + b^2",
    # Not a law of algebra: the claim that a concrete sum is its value. Kept in
    # the vocabulary so a numeric step is labelled truthfully instead of being
    # dressed up as distributivity or associativity.
    "arithmetic_evaluation": "6 * 7 = 42 (computed exactly, no variables)",
    "equality_congruence_additive": "a = b implies a + c = b + c",
    "equality_congruence_multiplicative": "a = b implies a * c = b * c, c != 0",
}

# Real traces are prose with calculator annotations, not clean "a = b" pairs:
#   "Natalia sold 48/2 = <<48/2=24>>24 clips in May."
ANNOTATION = re.compile(r"<<([^<>]{1,80})=([^<>]{1,40})>>")

MAX_INPUT_CHARS = 200
MAX_TERMS = 64
MAX_EXPONENT = 12

_BIN_OPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^",
}
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)


class AxiomError(ValueError):
    """Raised when an expression is outside the symbolic scope."""


def parse_expression(text: str) -> ast.Expression:
    """Parse ``+ - * / ^ ( )`` over numbers and single-letter variables."""
    if not isinstance(text, str):
        raise AxiomError("expression must be a string")
    source = text.strip()
    if not source or len(source) > MAX_INPUT_CHARS:
        raise AxiomError("expression is empty or too long")
    if "^" in source:
        source = _caret_to_power(source)
    if any(character in source for character in "=<>!,"):
        raise AxiomError("expression must not contain relations")
    source = _exact_decimals(source)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise AxiomError(f"cannot parse expression: {exc.msg}") from exc
    if any(not isinstance(node, _ALLOWED_NODES) for node in ast.walk(tree)):
        raise AxiomError("expression contains an unsupported construct")
    if any(isinstance(node, ast.Name) and len(node.id) != 1 for node in ast.walk(tree)):
        raise AxiomError("variables must be single letters")
    return tree


# A decimal literal reaches the AST as a binary float, which loses digits at
# magnitudes like -18471244667.953268. Rewriting the *source* to an exact
# fraction first keeps verification exact for decimal arithmetic.
_DECIMAL_LITERAL = re.compile(r"(?<![\w.])(\d+\.\d+(?:[eE][-+]?\d+)?)(?![\w.])")


def _exact_decimals(source: str) -> str:
    def replace(match: re.Match) -> str:
        value = Fraction(match.group(1))
        return f"({value.numerator}/{value.denominator})"
    return _DECIMAL_LITERAL.sub(replace, source)


def _caret_to_power(source: str) -> str:
    """Rewrite ``x^2`` as ``x**2`` without touching anything else."""
    out = []
    for index, character in enumerate(source):
        if character == "^":
            out.append("**")
        else:
            out.append(character)
    return "".join(out)


# --------------------------------------------------------------------------- #
# canonical polynomial form
# --------------------------------------------------------------------------- #

Monomial = tuple[tuple[str, int], ...]
Polynomial = dict[Monomial, Fraction]


def canonical(text: str) -> Polynomial:
    """Expand an expression to ``{monomial: coefficient}`` with exact fractions."""
    tree = parse_expression(text)
    return _poly(tree.body)


def _poly(node) -> Polynomial:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise AxiomError("only numeric literals are allowed")
        value = Fraction(str(node.value))
        return {} if value == 0 else {(): value}
    if isinstance(node, ast.Name):
        if not node.id.isalpha() or len(node.id) != 1:
            raise AxiomError("variables must be single letters")
        return {((node.id, 1),): Fraction(1)}
    if isinstance(node, ast.UnaryOp):
        inner = _poly(node.operand)
        return _scale(inner, -1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.BinOp):
        left, right = _poly(node.left), _poly(node.right)
        if isinstance(node.op, ast.Add):
            return _add(left, right, 1)
        if isinstance(node.op, ast.Sub):
            return _add(left, right, -1)
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, ast.Pow):
            return _power(left, node.right)
        if isinstance(node.op, ast.Div):
            return _divide(left, right)
    raise AxiomError("unsupported operator")


def _scale(poly: Polynomial, factor) -> Polynomial:
    factor = Fraction(factor)
    if factor == 0:
        return {}
    scaled = {key: value * factor for key, value in poly.items()}
    return {key: value for key, value in scaled.items() if value != 0}


def _add(left: Polynomial, right: Polynomial, sign: int) -> Polynomial:
    result = dict(left)
    for key, value in right.items():
        result[key] = result.get(key, Fraction(0)) + sign * value
        if result[key] == 0:
            del result[key]
    if len(result) > MAX_TERMS:
        raise AxiomError("expression expands to too many terms")
    return result


def _multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    result: Polynomial = {}
    for key_a, value_a in left.items():
        for key_b, value_b in right.items():
            merged = dict(key_a)
            for name, power in key_b:
                merged[name] = merged.get(name, 0) + power
                if merged[name] > MAX_EXPONENT:
                    raise AxiomError("exponent exceeds the supported degree")
            key = tuple(sorted(merged.items()))
            result[key] = result.get(key, Fraction(0)) + value_a * value_b
            if result[key] == 0:
                del result[key]
    if len(result) > MAX_TERMS:
        raise AxiomError("expression expands to too many terms")
    return result


def _power(base: Polynomial, exponent_node) -> Polynomial:
    if not isinstance(exponent_node, ast.Constant) or isinstance(exponent_node.value, bool):
        raise AxiomError("exponents must be integer literals")
    exponent = exponent_node.value
    if not isinstance(exponent, int) or not 0 <= exponent <= MAX_EXPONENT:
        raise AxiomError("exponent must be an integer in 0..%d" % MAX_EXPONENT)
    result: Polynomial = {(): Fraction(1)}
    for _ in range(exponent):
        result = _multiply(result, base)
    return result


def _divide(numerator: Polynomial, denominator: Polynomial) -> Polynomial:
    if set(denominator) == {()}:
        divisor = denominator[()]
        if divisor == 0:
            raise AxiomError("division by zero")
        return _scale(numerator, Fraction(1) / divisor)
    raise AxiomError("division by a variable is outside the polynomial scope")


def differentiate(text: str, variable: str, order: int = 1) -> Polynomial:
    """Differentiate a polynomial exactly, ``order`` times, with respect to one variable.

    Exact, not numeric: the result is the same canonical form ``canonical()``
    produces, so it can be compared to a claimed answer with ``==``.
    """
    if not isinstance(variable, str) or len(variable) != 1 or not variable.isalpha():
        raise AxiomError("differentiate needs a single-letter variable")
    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise AxiomError("differentiation order must be a non-negative integer")
    polynomial = canonical(text)
    for _ in range(order):
        derived: Polynomial = {}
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
    return polynomial


def equivalent(first: str, second: str) -> bool:
    """True when both expressions have the same canonical polynomial."""
    return canonical(first) == canonical(second)


# --------------------------------------------------------------------------- #
# axiom attribution
# --------------------------------------------------------------------------- #

def _uses_operator(node, operator_type) -> bool:
    return any(isinstance(child, operator_type) for child in ast.walk(node))


def _has_binop(node, operator_type) -> bool:
    return any(isinstance(child, ast.BinOp) and isinstance(child.op, operator_type)
               for child in ast.walk(node))


def _shape(node) -> str:
    return ast.dump(node)


def identify_axioms(first: str, second: str) -> tuple[list[str], bool]:
    """Name the axioms whose shape appears in a valid rewrite.

    Returns ``(names, proven)``. ``proven`` is False when the two expressions are
    not equivalent — in that case no axiom is offered, because naming one would
    be a justification for a step that is simply wrong.
    """
    left_tree, right_tree = parse_expression(first), parse_expression(second)
    if canonical(first) != canonical(second):
        return [], False

    if not _has_variable(left_tree) and not _has_variable(right_tree):
        # Nothing to attribute: both sides are numbers, so the only claim is
        # that the arithmetic was done correctly (which equivalence proved).
        return ["arithmetic_evaluation"], True

    names: set[str] = set()
    for before, after in ((left_tree, right_tree), (right_tree, left_tree)):
        # Distribution is about *shape*, not the presence of a multiply:
        # 2*(x+3) -> 2*x+6 keeps multiplication on both sides but removes the
        # product-of-a-sum on one of them.
        if _has_product_of_sum(before) and not _has_product_of_sum(after):
            names.add("distributivity")
        if _has_sum_power(before) and not _has_sum_power(after):
            names.add("exponent_expansion")
        if _has_binop(before, ast.Sub) and not _has_binop(after, ast.Sub):
            names.add("subtraction_as_addition")
        if _has_binop(before, ast.Div) and not _has_binop(after, ast.Div):
            names.add("division_as_multiplication")
        if _contains_zero_addend(before) and not _contains_zero_addend(after):
            names.add("additive_identity")
        if _contains_one_factor(before) and not _contains_one_factor(after):
            names.add("multiplicative_identity")
        if _contains_zero_factor(before) and not _contains_zero_factor(after):
            names.add("multiplicative_zero")

    if _shape(left_tree) != _shape(right_tree):
        if _sorted_operands(left_tree) == _sorted_operands(right_tree):
            names.add("commutativity_of_addition")
    # If no law's shape appeared, say so rather than inventing one.
    return sorted(names) or ["algebraic_equivalence"], True


def _is_sum(node) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))


def _has_variable(node) -> bool:
    return any(isinstance(child, ast.Name) for child in ast.walk(node))


def _has_product_of_sum(node) -> bool:
    """True when a multiplication has a sum on either side (a * (b + c))."""
    return any(
        isinstance(child, ast.BinOp) and isinstance(child.op, ast.Mult)
        and (_is_sum(child.left) or _is_sum(child.right))
        for child in ast.walk(node)
    )


def _has_sum_power(node) -> bool:
    """True for a power of a sum, e.g. (x + 1)^2."""
    return any(
        isinstance(child, ast.BinOp) and isinstance(child.op, ast.Pow)
        and _is_sum(child.left)
        for child in ast.walk(node)
    )


def _contains_zero_addend(node) -> bool:
    return any(
        isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Add, ast.Sub))
        and (getattr(child.left, "value", None) == 0 or getattr(child.right, "value", None) == 0)
        for child in ast.walk(node)
    )


def _contains_one_factor(node) -> bool:
    return any(
        isinstance(child, ast.BinOp) and isinstance(child.op, ast.Mult)
        and (getattr(child.left, "value", None) == 1 or getattr(child.right, "value", None) == 1)
        for child in ast.walk(node)
    )


def _contains_zero_factor(node) -> bool:
    return any(
        isinstance(child, ast.BinOp) and isinstance(child.op, ast.Mult)
        and (getattr(child.left, "value", None) == 0 or getattr(child.right, "value", None) == 0)
        for child in ast.walk(node)
    )


def _sorted_operands(node) -> list[str]:
    return sorted(ast.dump(child) for child in ast.walk(node)
                  if isinstance(child, (ast.Name, ast.Constant)))


# --------------------------------------------------------------------------- #
# auditing a solution
# --------------------------------------------------------------------------- #

def audit_step(line: str) -> dict:
    """Check one ``left = right`` step and name the axiom that licenses it."""
    text = " ".join(str(line).split())
    if not text:
        return {"line": str(line)[:200], "verdict": "empty"}
    if text.count("=") != 1:
        return {"line": text[:200], "verdict": "unparsed",
                "reason": "a checkable step must contain exactly one '='"}
    left, right = (part.strip() for part in text.split("="))
    try:
        names, proven = identify_axioms(left, right)
    except AxiomError as exc:
        return {"line": text[:200], "verdict": "unparsed", "reason": str(exc)}
    if not proven:
        return {"line": text[:200], "verdict": "invalid",
                "reason": "the two sides are not equivalent", "left": left, "right": right}
    return {"line": text[:200], "verdict": "valid", "axioms": names,
            "left": left, "right": right}


def audit_prose_step(line: str) -> dict:
    """Audit the checkable equations embedded in a prose step.

    A sentence like "she sold 48/2 = <<48/2=24>>24 clips" states one equation
    inside markup. Each embedded equation is checked and attributed; the prose
    itself is never claimed to be verified.
    """
    text = " ".join(str(line).split())
    pairs = ANNOTATION.findall(text)
    if not pairs:
        return {"line": text[:200], "verdict": "unparsed",
                "reason": "no embedded equation of the form <<expr=result>>"}
    checks, axioms, invalid = [], set(), []
    for left, right in pairs:
        try:
            names, proven = identify_axioms(left, right)
        except AxiomError as exc:
            invalid.append({"left": left, "right": right, "reason": str(exc)})
            continue
        if not proven:
            invalid.append({"left": left, "right": right, "reason": "not equivalent"})
        else:
            checks.append({"left": left, "right": right, "axioms": names})
            axioms.update(names)
    if invalid:
        return {"line": text[:200], "verdict": "invalid", "invalid": invalid,
                "checked": len(checks)}
    return {"line": text[:200], "verdict": "valid", "checked": len(checks),
            "axioms": sorted(axioms)}


def audit_step_any(line: str) -> dict:
    """Strict pair first; fall back to embedded equations for prose steps."""
    strict = audit_step(line)
    if strict["verdict"] != "unparsed":
        return strict
    prose = audit_prose_step(line)
    return prose if prose["verdict"] != "unparsed" else strict


def audit_solution(steps, *, prose: bool = True) -> dict:
    """Audit a whole solution; report the first step that fails and stop counting."""
    check = audit_step_any if prose else audit_step
    results = [check(step) for step in steps]
    valid = [item for item in results if item["verdict"] == "valid"]
    invalid = [item for item in results if item["verdict"] == "invalid"]
    unparsed = [item for item in results if item["verdict"] == "unparsed"]
    used: dict[str, int] = {}
    for item in valid:
        for name in item.get("axioms", []):
            used[name] = used.get(name, 0) + 1
    return {
        "steps": len(results),
        "valid": len(valid),
        "invalid": len(invalid),
        "unparsed": len(unparsed),
        "first_invalid": invalid[0] if invalid else None,
        "axioms_used": dict(sorted(used.items(), key=lambda kv: -kv[1])),
        "steps_detail": results,
    }


# --------------------------------------------------------------------------- #
# equations: does a rewrite preserve the solution set?
# --------------------------------------------------------------------------- #

def linear_coefficients(equation: str) -> tuple[Fraction, Fraction, str]:
    """Reduce ``lhs = rhs`` to ``a*x + b = 0`` over one variable.

    Returns ``(a, b, variable_text)``. Raises AxiomError when the equation is
    not linear in exactly one variable, so nothing is guessed.
    """
    if not isinstance(equation, str) or equation.count("=") != 1:
        raise AxiomError("an equation must contain exactly one '='")
    left, right = (part.strip() for part in equation.split("="))
    difference = _add(canonical(left), canonical(right), -1)
    variables = {name for monomial in difference for name, _ in monomial}
    if len(variables) > 1:
        raise AxiomError("more than one variable is outside the linear scope")
    variable = next(iter(variables), "")
    a = Fraction(0)
    b = Fraction(0)
    for monomial, coefficient in difference.items():
        if not monomial:
            b += coefficient
        elif len(monomial) == 1 and monomial[0][1] == 1:
            a += coefficient
        else:
            raise AxiomError("equation is not linear in its variable")
    return a, b, variable


def solve_linear(equation: str) -> dict:
    """Exact solution of a linear equation: one value, 'identity', or 'none'."""
    a, b, variable = linear_coefficients(equation)
    if a == 0 and b == 0:
        return {"kind": "identity", "variable": variable, "value": None}
    if a == 0:
        return {"kind": "inconsistent", "variable": variable, "value": None}
    value = -b / a
    return {"kind": "unique", "variable": variable, "value": value}


def check_equation_step(before: str, after: str) -> dict:
    """Check that one step preserves the solution set, and name what licensed it.

    This is the logical claim a worked solution actually makes: not "these two
    expressions are equal" but "this equation has the same solutions as that
    one". Attribute: adding the same quantity to both sides, multiplying both
    sides by the same non-zero factor, or a rewrite that is merely equivalent.
    """
    try:
        first = solve_linear(before)
        second = solve_linear(after)
        before_a, before_b, _ = linear_coefficients(before)
        after_a, after_b, _ = linear_coefficients(after)
    except AxiomError as exc:
        return {"valid": None, "verdict": "unparsed", "reason": str(exc)}

    same = (
        first["kind"] == second["kind"] == "unique"
        and first["value"] == second["value"]
    ) or (first["kind"] == second["kind"] and first["kind"] != "unique")

    if not same:
        return {"valid": False, "verdict": "invalid",
                "reason": "the step changes the solution set",
                "before": first, "after": second}

    # Attribute by what happened to EACH SIDE, not to the reduced coefficients:
    # "2x + 3 = 7" -> "2x = 4" subtracts 3 from both sides, which leaves the
    # reduced (a, b) pair unchanged and looks multiplicative if misread.
    lhs_before, rhs_before = _sides(before)
    lhs_after, rhs_after = _sides(after)
    delta_left = _add(lhs_after, lhs_before, -1)
    delta_right = _add(rhs_after, rhs_before, -1)
    # A *non-zero* constant delta is what the additive congruence claims. A
    # zero delta means nothing was added: "1*x + 0 = 6" -> "x = 6" is a rewrite
    # inside each side, and calling it "added zero to both sides" would name a
    # law that did no work.
    if delta_left and delta_left == delta_right and set(delta_left) == {()}:
        return {"valid": True, "verdict": "valid",
                "axiom": "equality_congruence_additive",
                "reason": "the same constant was added to both sides"}
    left_factor = _scale_factor(lhs_before, lhs_after)
    right_factor = _scale_factor(rhs_before, rhs_after)
    # Ignore the side that was 0 and stayed 0: "0 -> 0" holds for every factor,
    # so "-3*x = 0" -> "x = 0" is multiplication by -1/3, not "no law isolated".
    constrained = [factor for factor in (left_factor, right_factor)
                   if factor is not _UNCONSTRAINED_SCALE]
    if (len(constrained) == 2 and constrained[0] is not None
            and constrained[0] == constrained[1] and constrained[0] != 1):
        return {"valid": True, "verdict": "valid",
                "axiom": "equality_congruence_multiplicative",
                "reason": f"both sides multiplied by {_format_number(constrained[0])}"}
    if len(constrained) == 1 and constrained[0] not in (None, 1):
        return {"valid": True, "verdict": "valid",
                "axiom": "equality_congruence_multiplicative",
                "reason": (f"both sides multiplied by {_format_number(constrained[0])} "
                           "(the other side was zero and stayed zero)")}
    return {"valid": True, "verdict": "valid", "axiom": "equivalence_preserving_rewrite",
            "reason": "same solution set, no single law isolated"}


def _sides(equation: str) -> tuple[Polynomial, Polynomial]:
    left, right = (part.strip() for part in equation.split("="))
    return canonical(left), canonical(right)


# Sentinel: the pair is 0 -> 0, which every k satisfies, so it constrains nothing.
_UNCONSTRAINED_SCALE = object()


def _scale_factor(before: Polynomial, after: Polynomial):
    """Return k when ``after == k * before``, None when it is not a scaling.

    A zero side going to zero is returned as ``_UNCONSTRAINED_SCALE``: it is
    consistent with any factor, so it must not veto the other side's factor.
    """
    if not before and not after:
        return _UNCONSTRAINED_SCALE
    if not before or not after:
        return None
    if set(before) != set(after):
        return None
    ratios = {after[key] / before[key] for key in before}
    return ratios.pop() if len(ratios) == 1 else None


def worked_linear_trace(equation: str) -> dict:
    """Produce a step-by-step solution where every step is machine-checked.

    Each step is only emitted if ``check_equation_step`` accepts it, so a trace
    that comes out of here cannot contain an unjustified move.
    """
    a, b, variable = linear_coefficients(equation)
    if variable == "":
        raise AxiomError("equation has no variable to solve for")
    if a == 0:
        raise AxiomError("equation is not solvable for its variable")

    steps: list[dict] = []
    current = " ".join(equation.split())
    lhs, _ = _sides(current)
    if () in lhs and b != 0:
        next_equation = f"{_format_term(a, variable)} = {_format_number(-b)}"
        verdict = check_equation_step(current, next_equation)
        if not verdict["valid"]:
            raise AxiomError(f"internal step rejected: {verdict['reason']}")
        steps.append({"equation": next_equation, "from": current,
                      "axiom": verdict["axiom"], "reason": verdict["reason"]})
        current = next_equation
    if a != 1:
        next_equation = f"{variable} = {_format_number(-b / a)}"
        if next_equation == current:  # already in solved form
            next_equation = ""
        if next_equation:
            verdict = check_equation_step(current, next_equation)
            if not verdict["valid"]:
                raise AxiomError(f"internal step rejected: {verdict['reason']}")
            steps.append({"equation": next_equation, "from": current,
                          "axiom": verdict["axiom"], "reason": verdict["reason"]})
            current = next_equation
    solution = solve_linear(equation)
    if not steps:
        # Already solved apart from how it is written ("1*x + 0 = 6"): there is
        # still one honest step - rewriting each side to its value - and emitting
        # no step at all would let a caller report an empty trace as "verified".
        simplified = f"{variable} = {_format_number(solution['value'])}"
        if " ".join(simplified.split()) != current:
            verdict = check_equation_step(current, simplified)
            if verdict["valid"]:
                steps.append({"equation": simplified, "from": current,
                              "axiom": verdict["axiom"], "reason": verdict["reason"]})
                current = simplified
    return {"equation": " ".join(equation.split()), "steps": steps,
            "answer": _format_number(solution["value"]), "variable": variable,
            "verified": bool(steps) and all(
                check_equation_step(step["from"], step["equation"])["valid"]
                for step in steps)}


def _format_number(value: Fraction) -> str:
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _format_term(coefficient: Fraction, variable: str) -> str:
    if coefficient == 1:
        return variable
    if coefficient == -1:
        return f"-{variable}"
    return f"{_format_number(coefficient)}*{variable}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check an algebraic step against ULTRON's axioms."
    )
    parser.add_argument("--check", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="verify two expressions are equivalent and name the axiom")
    parser.add_argument("--audit", metavar="FILE",
                        help="audit a text file of 'left = right' steps, one per line")
    parser.add_argument("--step", nargs=2, metavar=("BEFORE", "AFTER"),
                        help="check that an equation step preserves its solutions")
    parser.add_argument("--solve", metavar="EQUATION", help="solve a linear equation exactly")
    parser.add_argument("--trace", metavar="EQUATION", help="emit a verified worked trace")
    parser.add_argument("--axioms", action="store_true", help="list the axiom set")
    args = parser.parse_args(argv)

    if args.axioms:
        print(json.dumps(AXIOMS, indent=2))
        return 0
    if args.check:
        left, right = args.check
        try:
            names, proven = identify_axioms(left, right)
        except AxiomError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"left": left, "right": right, "equivalent": proven,
                          "axioms": names}, indent=2))
        return 0 if proven else 1
    if args.step:
        before, after = args.step
        verdict = check_equation_step(before, after)
        print(json.dumps(verdict, indent=2, default=str))
        return 0 if verdict["valid"] else 1
    if args.solve:
        try:
            print(json.dumps(solve_linear(args.solve), indent=2, default=str))
        except AxiomError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.trace:
        try:
            print(json.dumps(worked_linear_trace(args.trace), indent=2, default=str))
        except AxiomError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.audit:
        path = Path(args.audit)
        if not path.is_file():
            print(f"error: no such file: {path}", file=sys.stderr)
            return 2
        report = audit_solution(path.read_text(encoding="utf-8").splitlines())
        report.pop("steps_detail")
        print(json.dumps(report, indent=2))
        return 0 if report["invalid"] == 0 else 1
    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
