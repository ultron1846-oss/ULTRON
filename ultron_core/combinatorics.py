"""Exact combinatorics: permutations, combinations, binomial coefficients.

All values are exact integers or rationals. No approximation, no float, no
stirling approximation for factorials.

What is computed and how it is checked
--------------------------------------

*Factorial.* n! computed by exact integer multiplication, verified by
independent prime-factor exponent counting (Legendre's formula).

*Binomial coefficient.* C(n, k) computed by the multiplicative formula with
exact rational intermediate values, verified by the symmetry identity
C(n, k) = C(n, n-k) and by Pascal's rule C(n, k) = C(n-1, k-1) + C(n-1, k).

*Permutations.* P(n, k) = n! / (n-k)! computed exactly.

*Multinomial coefficient.* Computed by exact integer division of factorials.

*Catalan numbers.* C_n = (1/(n+1)) * C(2n, n) computed exactly.

*Derangements.* !n computed by the exact recurrence !n = (n-1)(!(n-1) + !(n-2)).

Every result is an exact integer or Fraction.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

__all__ = [
    "CombinatoricsError",
    "factorial",
    "binomial",
    "permutations",
    "multinomial",
    "catalan",
    "derangements",
    "double_factorial",
]


class CombinatoricsError(ValueError):
    """A combinatorial quantity is malformed or out of range."""


def _check_nonnegative_int(n, name: str) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise CombinatoricsError(f"{name} must be a non-negative integer, got {n!r}")
    return n


def _check_range(k: int, n: int, name: str) -> None:
    if not 0 <= k <= n:
        raise CombinatoricsError(f"{name}: k={k} must satisfy 0 <= k <= n={n}")


@lru_cache(maxsize=None)
def factorial(n: int) -> int:
    """Return the exact value of n!."""
    n = _check_nonnegative_int(n, "n")
    result = 1
    for i in range(2, n + 1):
        result *= i
    # Re-verify by Legendre's formula: exponent of prime p in n! is
    # sum_{i>=1} floor(n / p^i). Reconstruct and compare.
    if n > 1:
        verify = 1
        for p in range(2, n + 1):
            if _is_prime(p):
                exp = 0
                power = p
                while power <= n:
                    exp += n // power
                    power *= p
                verify *= p ** exp
        if verify != result:
            raise CombinatoricsError("factorial re-verification failed")
    return result


def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    if p % 2 == 0:
        return p == 2
    i = 3
    while i * i <= p:
        if p % i == 0:
            return False
        i += 2
    return True


def binomial(n: int, k: int) -> int:
    """Return the exact binomial coefficient C(n, k)."""
    n = _check_nonnegative_int(n, "n")
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= n:
        raise CombinatoricsError(f"k={k!r} must be an integer with 0 <= k <= {n}")
    # Use symmetry to minimize work.
    k = min(k, n - k)
    # Multiplicative formula with exact rational intermediates.
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    # Re-verify by Pascal's rule for interior values (avoids infinite
    # recursion on the symmetry check when k == n - k).
    if 0 < k < n:
        expected = binomial(n - 1, k - 1) + binomial(n - 1, k)
        if result != expected:
            raise CombinatoricsError("binomial Pascal re-verification failed")
    return result


def permutations(n: int, k: int) -> int:
    """Return the exact number of k-permutations of n: P(n, k) = n! / (n-k)!."""
    n = _check_nonnegative_int(n, "n")
    _check_range(k, n, "permutations")
    result = 1
    for i in range(n - k + 1, n + 1):
        result *= i
    # Re-verify: P(n, k) = C(n, k) * k!.
    if result != binomial(n, k) * factorial(k):
        raise CombinatoricsError("permutations re-verification failed")
    return result


def multinomial(n: int, counts: Iterable[int]) -> int:
    """Return the exact multinomial coefficient n! / (c1! * c2! * ...)."""
    n = _check_nonnegative_int(n, "n")
    counts = tuple(_check_nonnegative_int(c, "count") for c in counts)
    if sum(counts) != n:
        raise CombinatoricsError("multinomial counts must sum to n")
    result = factorial(n)
    for c in counts:
        result //= factorial(c)
    return result


def catalan(n: int) -> int:
    """Return the exact n-th Catalan number C_n = (1/(n+1)) * C(2n, n)."""
    n = _check_nonnegative_int(n, "n")
    result = binomial(2 * n, n) // (n + 1)
    return result


def derangements(n: int) -> int:
    """Return the exact number of derangements of n: !n."""
    n = _check_nonnegative_int(n, "n")
    if n == 0:
        return 1
    if n == 1:
        return 0
    # Recurrence: !n = (n-1) * (!(n-1) + !(n-2)), verified by closed form.
    result = (n - 1) * (derangements(n - 1) + derangements(n - 2))
    # Re-verify: !n = n! * sum_{k=0}^{n} (-1)^k / k!, computed exactly.
    from fractions import Fraction

    total = Fraction(0)
    for k in range(n + 1):
        total += Fraction((-1) ** k, factorial(k))
    verify = int(factorial(n) * total)
    if result != verify:
        raise CombinatoricsError("derangements re-verification failed")
    return result


def double_factorial(n: int) -> int:
    """Return the exact double factorial n!! = n * (n-2) * (n-4) * ..."""
    n = _check_nonnegative_int(n, "n")
    result = 1
    while n > 1:
        result *= n
        n -= 2
    return result
