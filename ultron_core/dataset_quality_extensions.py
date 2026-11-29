"""Conservative schema-v1 task equivalence and boundary diagnostics.

These helpers analyze already validated rows only. They do not generate data,
change a corpus, or certify human-curated semantic quality.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from math import gcd
import hashlib
import json


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected a strict integer")
    return value


def _fraction(value: object) -> Fraction:
    if not isinstance(value, str):
        raise ValueError("expected canonical rational text")
    parsed = Fraction(value)
    if str(parsed) != value:
        raise ValueError("rational text is not canonical")
    return parsed


def _polynomial(parameters: Mapping[str, object]) -> tuple[tuple[int, int], ...]:
    raw = parameters.get("coefficients")
    if not isinstance(raw, str):
        raise ValueError("coefficient payload must be text")
    pairs = json.loads(raw)
    if not isinstance(pairs, list) or not pairs or json.dumps(pairs) != raw:
        raise ValueError("coefficient payload is not canonical")
    values: dict[int, int] = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid coefficient pair")
        power, coefficient = _integer(pair[0]), _integer(pair[1])
        if power < 0 or power in values:
            raise ValueError("invalid or duplicate polynomial power")
        values[power] = coefficient
    return tuple(sorted(values.items()))


def _primitive_equation(values: tuple[int, ...]) -> tuple[int, ...]:
    if not values or any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("equation coefficients must be strict integers")
    divisor = 0
    for value in values:
        divisor = gcd(divisor, abs(value))
    if divisor == 0:
        raise ValueError("equation cannot be identically zero")
    reduced = tuple(value // divisor for value in values)
    first_nonzero = next(value for value in reduced if value)
    if first_nonzero < 0:
        reduced = tuple(-value for value in reduced)
    return reduced


def semantic_task_signature(row: object) -> tuple[str, str] | None:
    """Return (SHA-256, rule) for exact equivalence in a conservative subset.

    The transforms are exact for the supported task grammar:
    commutative operand order, scalar-normalized linear equations, additive
    constants for derivatives, row order/scaling for 2x2 systems, and
    determinant invariance under matrix transpose. Unsupported transformations
    deliberately return no signature; this is not a general CAS equivalence
    checker or fuzzy semantic-near-duplicate model.
    """
    if not isinstance(row, Mapping):
        return None
    topic = row.get("topic")
    parameters = row.get("generation_parameters")
    if not isinstance(topic, str) or not isinstance(parameters, Mapping):
        return None
    try:
        rule: str
        canonical: object
        if topic == "arithmetic":
            if set(parameters) != {"a", "operator", "b"}:
                return None
            a, b = _integer(parameters["a"]), _integer(parameters["b"])
            operator = parameters["operator"]
            if operator not in ("+", "-", "*"):
                return None
            operands = sorted((a, b)) if operator in ("+", "*") else (a, b)
            rule = "commutative_operand_order" if operator in ("+", "*") else "ordered_operands"
            canonical = (operator, tuple(operands))
        elif topic == "rational_arithmetic":
            if set(parameters) != {"a", "operator", "b"}:
                return None
            a, b = _fraction(parameters["a"]), _fraction(parameters["b"])
            operator = parameters["operator"]
            if operator not in ("+", "-", "*", "/") or (operator == "/" and b == 0):
                return None
            operands = sorted((str(a), str(b)), key=lambda value: Fraction(value)) if operator in ("+", "*") else (str(a), str(b))
            rule = "commutative_operand_order" if operator in ("+", "*") else "ordered_operands"
            canonical = (operator, tuple(operands))
        elif topic == "linear_equations":
            if set(parameters) != {"coefficient", "constant", "rhs"}:
                return None
            coefficient = _integer(parameters["coefficient"])
            constant = _integer(parameters["constant"])
            rhs = _integer(parameters["rhs"])
            if coefficient == 0:
                return None
            # coefficient*x + constant = rhs  <=>  coefficient*x + (constant-rhs)=0
            canonical = _primitive_equation((coefficient, constant - rhs))
            rule = "nonzero_scalar_equation_normalization"
        elif topic == "polynomial_derivative":
            if set(parameters) != {"degree", "coefficients"}:
                return None
            coefficients = _polynomial(parameters)
            # Adding a constant to the source polynomial leaves its derivative unchanged.
            canonical = tuple((power, value) for power, value in coefficients if power > 0 and value)
            if not canonical:
                return None
            rule = "derivative_ignores_additive_constant"
        elif topic == "polynomial_definite_integral":
            if set(parameters) != {"degree", "coefficients", "lower", "upper"}:
                return None
            coefficients = _polynomial(parameters)
            lower, upper = _fraction(parameters["lower"]), _fraction(parameters["upper"])
            if lower == upper:
                return None
            canonical = (coefficients, str(lower), str(upper))
            rule = "canonical_polynomial_and_ordered_bounds"
        elif topic == "matrix_determinant_2x2":
            if set(parameters) != {"a", "b", "c", "d"}:
                return None
            a, b, c, d = (_integer(parameters[key]) for key in ("a", "b", "c", "d"))
            matrix = (a, b, c, d)
            transpose = (a, c, b, d)
            canonical = min(matrix, transpose)
            rule = "determinant_transpose_invariance"
        elif topic == "linear_system_2x2":
            if set(parameters) != {"a", "b", "c", "d", "e", "f", "determinant"}:
                return None
            a, b, c, d, e, f = (
                _integer(parameters[key]) for key in ("a", "b", "c", "d", "e", "f")
            )
            first = _primitive_equation((a, b, -c))
            second = _primitive_equation((d, e, -f))
            canonical = tuple(sorted((first, second)))
            rule = "equation_row_order_and_nonzero_scalar_normalization"
        else:
            return None

        payload = json.dumps(
            {"topic": topic, "canonical": canonical},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest(), rule
    except (ArithmeticError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def boundary_case_tags(row: object) -> tuple[str, ...]:
    """Classify explicit parameter-boundary patterns for validated schema-v1 rows.

    Ranges match the current deterministic generator, not broader mathematical
    domains. Tags describe positive examples present in a corpus; they do not
    replace rejected-input/adversarial negative tests.
    """
    if not isinstance(row, Mapping):
        return ()
    topic = row.get("topic")
    parameters = row.get("generation_parameters")
    if not isinstance(topic, str) or not isinstance(parameters, Mapping):
        return ()
    tags: set[str] = set()
    try:
        if topic == "arithmetic":
            a, b = _integer(parameters["a"]), _integer(parameters["b"])
            if a == 0 or b == 0:
                tags.add("zero_operand")
            if abs(a) == 1 or abs(b) == 1:
                tags.add("unit_operand")
            if abs(a) == 50 or abs(b) == 50:
                tags.add("sampler_operand_extreme_50")
            if a + b == 0 or a - b == 0 or a * b == 0:
                # Restrict result-zero detection to the selected operation.
                operator = parameters["operator"]
                result = a + b if operator == "+" else a - b if operator == "-" else a * b
                if result == 0:
                    tags.add("zero_result")
        elif topic == "rational_arithmetic":
            a, b = _fraction(parameters["a"]), _fraction(parameters["b"])
            if a == 0 or b == 0:
                tags.add("zero_operand")
            if abs(a) == 1 or abs(b) == 1:
                tags.add("unit_value_operand")
            if a.denominator == 1 or b.denominator == 1:
                tags.add("integer_rational_operand")
            if a.denominator == 12 or b.denominator == 12:
                tags.add("maximum_reduced_denominator_12")
            if abs(a.numerator) == 12 or abs(b.numerator) == 12:
                tags.add("maximum_reduced_numerator_12")
            if parameters["operator"] == "/" and b == 1:
                tags.add("unit_divisor")
        elif topic == "linear_equations":
            coefficient = _integer(parameters["coefficient"])
            constant, rhs = _integer(parameters["constant"]), _integer(parameters["rhs"])
            solution = Fraction(rhs - constant, coefficient)
            if abs(coefficient) == 1:
                tags.add("unit_linear_coefficient")
            if abs(coefficient) == 9:
                tags.add("maximum_linear_coefficient_9")
            if abs(constant) == 20:
                tags.add("maximum_constant_magnitude_20")
            if abs(solution) == 12:
                tags.add("maximum_solution_magnitude_12")
        elif topic in ("polynomial_derivative", "polynomial_definite_integral"):
            coefficients = _polynomial(parameters)
            powers = [power for power, _ in coefficients]
            values = dict(coefficients)
            degree = max(powers)
            if degree == (2 if topic == "polynomial_derivative" else 1):
                tags.add("minimum_degree")
            if degree == (5 if topic == "polynomial_derivative" else 4):
                tags.add("maximum_degree")
            if values.get(0, 0) == 0:
                tags.add("zero_constant_term")
            if any(abs(value) == 5 for value in values.values()):
                tags.add("maximum_coefficient_magnitude_5")
            if any(values.get(power, 0) == 0 for power in range(degree)):
                tags.add("zero_lower_order_coefficient")
            if topic == "polynomial_definite_integral":
                lower, upper = _fraction(parameters["lower"]), _fraction(parameters["upper"])
                if lower > upper:
                    tags.add("reversed_integration_bounds")
                if lower <= 0 <= upper:
                    tags.add("interval_contains_zero")
                if abs(lower) == Fraction(4, 1) or abs(upper) == Fraction(4, 1):
                    tags.add("maximum_bound_magnitude_4")
                if lower.denominator == 3 or upper.denominator == 3:
                    tags.add("third_fractional_bound")
        elif topic in ("matrix_determinant_2x2", "matrix_inverse_2x2"):
            keys = ("a", "b", "c", "d")
            values = tuple(_integer(parameters[key]) for key in keys)
            determinant = values[0] * values[3] - values[1] * values[2]
            if any(value == 0 for value in values):
                tags.add("zero_matrix_entry")
            edge = 9 if topic == "matrix_determinant_2x2" else 6
            if any(abs(value) == edge for value in values):
                tags.add(f"maximum_entry_magnitude_{edge}")
            if determinant == 0:
                tags.add("singular_matrix")
            if abs(determinant) == 1:
                tags.add("unit_determinant_near_singular")
        elif topic == "linear_system_2x2":
            a, b, c, d, e, f = (
                _integer(parameters[key]) for key in ("a", "b", "c", "d", "e", "f")
            )
            determinant = a * e - b * d
            if any(value == 0 for value in (a, b, d, e)):
                tags.add("zero_system_coefficient")
            if any(abs(value) == 5 for value in (a, b, d, e)):
                tags.add("maximum_system_coefficient_5")
            if abs(determinant) == 1:
                tags.add("unit_determinant_near_singular")
            x = Fraction(c * e - b * f, determinant)
            y = Fraction(a * f - c * d, determinant)
            if abs(x) == 5 or abs(y) == 5:
                tags.add("maximum_solution_magnitude_5")
    except (ArithmeticError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return ()
    return tuple(sorted(tags))
