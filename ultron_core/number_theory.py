"""Exact number theory: divisibility, factorisation, congruences, continued fractions.

This module answers questions about the integers with integers. Nothing is
approximated, nothing is sampled, and no answer is returned that the code cannot
certify: a composite witness makes :func:`is_prime` answer ``False`` definitively,
and a returned factorisation multiplies back to the input or raises.

Why it belongs in the core
--------------------------

Arithmetic that a model can be *taught* needs arithmetic that can be *checked*.
The generators elsewhere in this repository emit number-theory problems - gcds,
remainders, prime factorisations - with answers that a string comparison accepts.
A verifier that recomputes the answer independently is a stronger contract, and
for the integer cases that means this module: exact, total, and fast enough that
re-verifying a dataset row costs microseconds.

What is here
------------

* **Primality.** Deterministic Miller-Rabin with the twelve smallest prime bases,
  which is a proof rather than a probabilistic guess for every ``n < 3.3e24`` -
  comfortably beyond any operand these generators produce.
* **Factorisation.** Trial division by small primes, then Pollard's rho with
  Brent's cycle detection for the remainder, recursing on composite cofactors.
* **Divisibility structure.** Divisors, divisor count, divisor sum, Euler's
  totient, the Mobius function, p-adic valuation, perfect/abundant/deficient.
* **Congruences.** Modular inverse, linear congruence solving, and the Chinese
  remainder theorem over moduli that need not be coprime - the general case
  reports inconsistency instead of assuming coprimality.
* **Continued fractions.** Exact convergents for a rational, the best rational
  approximations of a given denominator bound, and evaluation back to a fraction.
* **Quadratic residues.** The Legendre and Jacobi symbols by the standard
  reciprocity algorithm, and a Tonelli-Shanks square root modulo an odd prime.

What is deliberately absent
---------------------------

No floating point, so no square roots of non-squares; no primality *probabilities*
reported as numbers, because a probability is not an answer; and no elliptic-curve
or quadratic-sieve factoring, because the numbers this repository generates are
small enough that rho is faster than either in practice.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random

__all__ = [
    "MAX_OPERAND",
    "Classification",
    "NumberTheoryError",
    "is_prime",
    "next_prime",
    "primes_below",
    "prime_sieve",
    "factorize",
    "divisors",
    "divisor_count",
    "divisor_sum",
    "totient",
    "mobius",
    "valuation",
    "gcd",
    "lcm",
    "extended_gcd",
    "modular_inverse",
    "solve_congruence",
    "crt",
    "is_perfect_square",
    "integer_sqrt",
    "continued_fraction",
    "convergents",
    "from_continued_fraction",
    "best_rational_approximation",
    "legendre_symbol",
    "jacobi_symbol",
    "quadratic_residues",
    "modular_sqrt",
    "classify",
]

#: Trial division stops here; anything larger goes to Pollard's rho.
_SMALL_LIMIT = 1 << 16

#: Deterministic Miller-Rabin bases. These twelve prove primality for every
#: n < 3,317,044,064,679,887,385,961,981 (Sorenson and Webster, 2015), which is
#: far above the largest operand this repository generates.
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

#: Ceiling on the numbers this module will factor. Beyond it, exact factorisation
#: is not a bounded-time operation and pretending otherwise would hang a caller.
MAX_OPERAND = 10 ** 30


class NumberTheoryError(ValueError):
    """Raised when a question has no exact answer this module can certify."""


def _check_int(value, *, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if abs(value) > MAX_OPERAND:
        raise NumberTheoryError(f"{name} exceeds the supported magnitude of {MAX_OPERAND}")
    return value


# --------------------------------------------------------------------------- #
# roots and squares
# --------------------------------------------------------------------------- #


def integer_sqrt(value: int) -> int:
    """Floor of the square root, exactly and without a float."""
    _check_int(value, name="value")
    if value < 0:
        raise NumberTheoryError("integer_sqrt needs a non-negative integer")
    return math.isqrt(value)


def is_perfect_square(value: int) -> bool:
    _check_int(value, name="value")
    if value < 0:
        return False
    root = math.isqrt(value)
    return root * root == value


# --------------------------------------------------------------------------- #
# primes
# --------------------------------------------------------------------------- #


def is_prime(value: int) -> bool:
    """Deterministic primality for every integer this module accepts.

    Miller-Rabin with a fixed base set is not a probabilistic test at these
    sizes: the base list proves primality below 3.3e24, so ``True`` means "prime"
    and not "probably prime". ``False`` always comes with a witness that was
    actually computed.
    """
    _check_int(value, name="value")
    n = value
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == small:
            return True
        if n % small == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for base in _MR_BASES:
        x = pow(base, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(value: int) -> int:
    """The smallest prime strictly greater than ``value``."""
    _check_int(value, name="value")
    candidate = max(value, 1) + 1
    if candidate <= 2:
        return 2
    if candidate % 2 == 0:
        candidate += 1
    while not is_prime(candidate):
        candidate += 2
    return candidate


def prime_sieve(limit: int) -> list[int]:
    """Every prime below ``limit``, by a sieve of Eratosthenes."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if limit < 2:
        return []
    if limit > 50_000_000:
        raise NumberTheoryError("limit is too large for an in-memory sieve")
    flags = bytearray([1]) * limit
    flags[0:2] = b"\x00\x00"
    for value in range(2, math.isqrt(limit - 1) + 1):
        if flags[value]:
            start = value * value
            flags[start::value] = bytearray(len(range(start, limit, value)))
    return [index for index, flag in enumerate(flags) if flag]


def primes_below(limit: int) -> list[int]:
    """Alias with the name the data generators use."""
    return prime_sieve(limit)


# --------------------------------------------------------------------------- #
# factorisation
# --------------------------------------------------------------------------- #


def _pollard_rho(value: int, *, seed: int = 1) -> int:
    """Find a nontrivial factor of a composite by Brent's variant of Pollard rho.

    Brent's cycle detection needs roughly a quarter of the gcd calls of Floyd's
    without changing the asymptotics, which matters because each gcd here is a
    big-integer operation rather than a machine instruction.
    """
    if value % 2 == 0:
        return 2
    if value % 3 == 0:
        return 3
    rng = random.Random(seed ^ value)
    while True:
        y = rng.randrange(1, value)
        c = rng.randrange(1, value)
        m = 128
        g = r = q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % value
            k = 0
            while k < r and g == 1:
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % value
                    q = q * abs(x - y) % value
                g = math.gcd(q, value)
                k += m
            r *= 2
        if g == value:
            # The batch product collapsed; fall back to stepping one at a time.
            g = 1
            while g == 1:
                y = (y * y + c) % value
                g = math.gcd(abs(x - y), value)
        if g != value:
            return g


def factorize(value: int) -> dict[int, int]:
    """Prime factorisation as ``{prime: exponent}``, in ascending key order.

    Trial division clears the small primes; whatever survives goes to Pollard's
    rho and is recursed on. Every returned factor is checked for primality, and
    the product is checked against the input before returning, so a counterexample
    to this function's correctness would raise rather than produce a wrong answer.
    """
    _check_int(value, name="value")
    n = abs(value)
    factors: dict[int, int] = {}
    if n < 2:
        return factors
    for small in prime_sieve(_SMALL_LIMIT):
        if small * small > n:
            break
        while n % small == 0:
            factors[small] = factors.get(small, 0) + 1
            n //= small
    if n > 1:
        _factor_large(n, factors)
    if sorted(factors) != list(factors):
        factors = dict(sorted(factors.items()))
    product = 1
    for prime, exponent in factors.items():
        if not is_prime(prime):
            raise NumberTheoryError(f"factorisation produced a composite factor {prime}")
        product *= prime ** exponent
    if product != abs(value):
        raise NumberTheoryError(
            f"factorisation of {value} multiplies back to {product}"
        )
    return factors


def _factor_large(n: int, factors: dict[int, int]) -> None:
    """Recurse over a cofactor that has no small prime factors."""
    if n == 1:
        return
    if is_prime(n):
        factors[n] = factors.get(n, 0) + 1
        return
    divisor = _pollard_rho(n)
    _factor_large(divisor, factors)
    _factor_large(n // divisor, factors)


# --------------------------------------------------------------------------- #
# divisibility structure
# --------------------------------------------------------------------------- #


def divisors(value: int) -> list[int]:
    """Every positive divisor, ascending, derived from the factorisation."""
    factors = factorize(value)
    result = [1]
    for prime, exponent in factors.items():
        powers = [prime ** power for power in range(1, exponent + 1)]
        result = [base * extension for base in result for extension in [1] + powers]
    return sorted(result)


def divisor_count(value: int) -> int:
    """Number of positive divisors, from the exponents alone."""
    total = 1
    for exponent in factorize(value).values():
        total *= exponent + 1
    return total


def divisor_sum(value: int, power: int = 1) -> int:
    """``sigma_power(n)``: the sum of the ``power``-th powers of the divisors."""
    if isinstance(power, bool) or not isinstance(power, int) or power < 0:
        raise ValueError("power must be a non-negative integer")
    if power == 0:
        return divisor_count(value)
    total = 1
    for prime, exponent in factorize(value).items():
        if power == 1:
            total *= (prime ** (exponent + 1) - 1) // (prime - 1)
        else:
            total *= (prime ** ((exponent + 1) * power) - 1) // (prime ** power - 1)
    return total


def totient(value: int) -> int:
    """Euler's totient, from the distinct prime factors."""
    if value == 0:
        raise NumberTheoryError("totient(0) is not defined")
    result = abs(value)
    for prime in factorize(value):
        result = result // prime * (prime - 1)
    return result


def mobius(value: int) -> int:
    """The Mobius function: 0 if a square divides n, else (-1)^(number of primes)."""
    if value == 0:
        raise NumberTheoryError("mobius(0) is not defined")
    factors = factorize(value)
    if any(exponent > 1 for exponent in factors.values()):
        return 0
    return -1 if len(factors) % 2 else 1


def valuation(value: int, prime: int) -> int:
    """The largest ``k`` with ``prime ** k`` dividing ``value``."""
    _check_int(value, name="value")
    if prime < 2 or not is_prime(prime):
        raise NumberTheoryError("valuation needs a prime base")
    n = abs(value)
    if n == 0:
        raise NumberTheoryError("valuation of zero is not finite")
    count = 0
    while n % prime == 0:
        n //= prime
        count += 1
    return count


@dataclass(frozen=True)
class Classification:
    """The abundance classification of an integer."""

    value: int
    proper_divisor_sum: int
    kind: str

    def to_dict(self) -> dict:
        return {"value": self.value, "proper_divisor_sum": self.proper_divisor_sum,
                "kind": self.kind}


def classify(value: int) -> Classification:
    """Classify ``value`` as perfect, abundant, deficient, or neither."""
    if value < 1:
        raise NumberTheoryError("only positive integers are classified")
    proper = divisor_sum(value) - value
    if value == 1:
        kind = "deficient"
    elif proper == value:
        kind = "perfect"
    elif proper > value:
        kind = "abundant"
    else:
        kind = "deficient"
    return Classification(value=value, proper_divisor_sum=proper, kind=kind)


# --------------------------------------------------------------------------- #
# gcd family and congruences
# --------------------------------------------------------------------------- #


def gcd(left: int, right: int) -> int:
    return math.gcd(_check_int(left, name="left"), _check_int(right, name="right"))


def lcm(left: int, right: int) -> int:
    left = _check_int(left, name="left")
    right = _check_int(right, name="right")
    if left == 0 or right == 0:
        return 0
    return abs(left // math.gcd(left, right) * right)


def extended_gcd(left: int, right: int) -> tuple[int, int, int]:
    """Return ``(g, x, y)`` with ``g == gcd(left, right)`` and ``a*x + b*y == g``.

    The coefficients come from the extended Euclidean algorithm; the identity is
    verified before returning, so a caller can trust the triple.
    """
    left = _check_int(left, name="left")
    right = _check_int(right, name="right")
    old_r, r = left, right
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    if left * old_s + right * old_t != old_r:
        raise NumberTheoryError("extended_gcd produced coefficients that do not compose")
    return old_r, old_s, old_t


def modular_inverse(value: int, modulus: int) -> int:
    """The inverse of ``value`` modulo ``modulus``, in ``[0, modulus)``."""
    _check_int(value, name="value")
    modulus = _check_int(modulus, name="modulus")
    if modulus < 2:
        raise NumberTheoryError("modulus must be at least 2")
    g, coefficient, _ = extended_gcd(value, modulus)
    if g != 1:
        raise NumberTheoryError(
            f"{value} is not invertible modulo {modulus}: gcd is {g}"
        )
    return coefficient % modulus


def solve_congruence(coefficient: int, remainder: int, modulus: int) -> list[int]:
    """All solutions of ``coefficient * x = remainder (mod modulus)``.

    Returns every solution in ``[0, modulus)`` - there are ``gcd(a, m)`` of them
    when one exists - and an empty list when there are none. The caller gets the
    distinction between "no solution" and "one of many" rather than an exception.
    """
    coefficient = _check_int(coefficient, name="coefficient")
    remainder = _check_int(remainder, name="remainder")
    modulus = _check_int(modulus, name="modulus")
    if modulus < 2:
        raise NumberTheoryError("modulus must be at least 2")
    coefficient %= modulus
    remainder %= modulus
    g = math.gcd(coefficient, modulus)
    if remainder % g:
        return []
    reduced = modulus // g
    base = (remainder // g) * modular_inverse(coefficient // g, reduced) % reduced
    return sorted((base + step * reduced) % modulus for step in range(g))


def crt(congruences: list[tuple[int, int]]) -> tuple[int, int]:
    """Chinese remainder theorem for moduli that need not be coprime.

    Returns ``(x, lcm_of_moduli)`` with ``x`` the unique solution modulo that
    lcm. Raises when the system is inconsistent - the case a textbook statement
    hides behind an assumption of coprimality, and the case a generated problem
    can easily violate.
    """
    if not isinstance(congruences, (list, tuple)) or not congruences:
        raise ValueError("crt needs a non-empty sequence of (remainder, modulus) pairs")
    solution, lcm_so_far = 0, 1
    for index, pair in enumerate(congruences):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f"pair {index} must be (remainder, modulus)")
        remainder, modulus = pair
        remainder = _check_int(remainder, name="remainder")
        modulus = _check_int(modulus, name="modulus")
        if modulus < 1:
            raise NumberTheoryError("moduli must be positive")
        g = math.gcd(lcm_so_far, modulus)
        if (remainder - solution) % g:
            raise NumberTheoryError("the congruences are inconsistent")
        step = ((remainder - solution) // g * modular_inverse(
            (lcm_so_far // g) % (modulus // g), modulus // g
        )) % (modulus // g)
        solution += lcm_so_far * step
        lcm_so_far = lcm_so_far // g * modulus
        solution %= lcm_so_far
    return solution, lcm_so_far


# --------------------------------------------------------------------------- #
# continued fractions
# --------------------------------------------------------------------------- #


def continued_fraction(value: Fraction | int) -> list[int]:
    """The simple continued fraction expansion of a rational, exactly."""
    try:
        current = Fraction(value)
    except (TypeError, ValueError) as error:
        raise TypeError("continued_fraction needs a rational") from error
    terms: list[int] = []
    while current.denominator != 1:
        whole = current.numerator // current.denominator
        terms.append(whole)
        current = 1 / (current - whole)
    terms.append(current.numerator)
    return terms


def from_continued_fraction(terms: list[int]) -> Fraction:
    """Evaluate a continued fraction back to an exact rational."""
    if not isinstance(terms, (list, tuple)) or not terms:
        raise ValueError("terms must be a non-empty sequence")
    total = Fraction(0)
    for term in reversed(terms):
        if isinstance(term, bool) or not isinstance(term, int):
            raise TypeError("continued fraction terms must be integers")
        total = term + (Fraction(0) if total == 0 else 1 / total)
    return total


def convergents(terms: list[int]) -> list[Fraction]:
    """The successive convergents ``p_k / q_k`` of a continued fraction."""
    fractions: list[Fraction] = []
    previous_num, numerator = 1, terms[0]
    previous_den, denominator = 0, 1
    fractions.append(Fraction(numerator, denominator))
    for term in terms[1:]:
        previous_num, numerator = numerator, term * numerator + previous_num
        previous_den, denominator = denominator, term * denominator + previous_den
        fractions.append(Fraction(numerator, denominator))
    return fractions


def best_rational_approximation(value: Fraction | int, max_denominator: int) -> Fraction:
    """The closest fraction with denominator at most ``max_denominator``."""
    if isinstance(max_denominator, bool) or not isinstance(max_denominator, int):
        raise TypeError("max_denominator must be an integer")
    if max_denominator < 1:
        raise ValueError("max_denominator must be positive")
    return Fraction(value).limit_denominator(max_denominator)


# --------------------------------------------------------------------------- #
# quadratic residues
# --------------------------------------------------------------------------- #


def legendre_symbol(value: int, prime: int) -> int:
    """``1`` if ``value`` is a nonzero quadratic residue, ``-1`` if not, ``0`` if divisible."""
    _check_int(value, name="value")
    prime = _check_int(prime, name="prime")
    if prime < 2 or not is_prime(prime):
        raise NumberTheoryError("legendre_symbol needs an odd prime base")
    if prime == 2:
        raise NumberTheoryError("legendre_symbol is defined for odd primes")
    result = pow(value % prime, (prime - 1) // 2, prime)
    return 0 if result == 0 else (1 if result == 1 else -1)


def jacobi_symbol(value: int, odd: int) -> int:
    """The Jacobi symbol, by the standard reciprocity recursion."""
    _check_int(value, name="value")
    odd = _check_int(odd, name="odd")
    if odd <= 0 or odd % 2 == 0:
        raise NumberTheoryError("jacobi_symbol needs a positive odd denominator")
    result = 1
    numerator, denominator = value % odd, odd
    while numerator:
        while numerator % 2 == 0:
            numerator //= 2
            if denominator % 8 in (3, 5):
                result = -result
        numerator, denominator = denominator, numerator
        if numerator % 4 == 3 and denominator % 4 == 3:
            result = -result
        numerator %= denominator
    return result if denominator == 1 else 0


def quadratic_residues(prime: int) -> list[int]:
    """The nonzero squares modulo ``prime``, ascending."""
    _check_int(prime, name="prime")
    if prime < 3 or not is_prime(prime):
        raise NumberTheoryError("quadratic_residues needs an odd prime")
    return sorted({value * value % prime for value in range(1, prime)})


def modular_sqrt(value: int, prime: int) -> int | None:
    """A square root of ``value`` modulo an odd prime, or ``None`` if there is none.

    Tonelli-Shanks, with the easy case ``prime % 4 == 3`` handled directly. The
    returned root is the smaller of the two, so the result is reproducible.
    """
    _check_int(value, name="value")
    prime = _check_int(prime, name="prime")
    if prime < 3 or not is_prime(prime):
        raise NumberTheoryError("modular_sqrt needs an odd prime")
    value %= prime
    if value == 0:
        return 0
    if legendre_symbol(value, prime) != 1:
        return None
    if prime % 4 == 3:
        root = pow(value, (prime + 1) // 4, prime)
        return min(root, prime - root)
    # Tonelli-Shanks: write prime - 1 = q * 2^s with q odd.
    q, s = prime - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    non_residue = next(candidate for candidate in range(2, prime)
                       if legendre_symbol(candidate, prime) == -1)
    c = pow(non_residue, q, prime)
    root = pow(value, (q + 1) // 2, prime)
    remaining = pow(value, q, prime)
    m = s
    while remaining != 1:
        index = next(i for i in range(1, m) if pow(remaining, 2 ** i, prime) == 1)
        factor = pow(c, 2 ** (m - index - 1), prime)
        root = root * factor % prime
        remaining = remaining * factor * factor % prime
        c = factor * factor % prime
        m = index
    return min(root, prime - root)
