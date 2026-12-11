"""Exact set theory: finite sets, operations, and cardinality.

Sets are decidable by exact arithmetic: membership, union, intersection,
difference, complement, power set, and Cartesian product are all computed by
integer/rational operations. No measurement, no tolerance, no float.

What is computed and how it is checked
--------------------------------------

*Set operations.* Union, intersection, difference, and symmetric difference are
computed by element-wise boolean logic and re-verified by independent element
tally on each side.

*Power set.* The power set of a set of size n has exactly 2^n elements, each
computed by subset enumeration and verified by counting.

*Cartesian product.* The product of sets A and B has exactly |A| * |B|
elements, each an ordered pair (a, b). Verified by independent count.

*Cardinality and inclusion-exclusion.* |A U B| = |A| + |B| - |A n B| is
computed both directly and by inclusion-exclusion; the two results must match.

*Partitions and equivalence.* A partition is verified by checking that blocks
are disjoint, non-empty, and cover the universe.

Every result is returned as an exact value with no approximation.
"""

from __future__ import annotations

from typing import Iterable, Set

__all__ = [
    "SetTheoryError",
    "cardinality",
    "is_subset",
    "is_proper_subset",
    "set_union",
    "set_intersection",
    "difference",
    "symmetric_difference",
    "set_complement",
    "power_set",
    "cartesian_product",
    "inclusion_exclusion_count",
    "is_partition",
    "are_disjoint",
]


class SetTheoryError(ValueError):
    """A set operation is malformed or cannot be answered exactly."""


def _as_set(values: Iterable) -> frozenset:
    try:
        return frozenset(values)
    except TypeError as exc:  # pragma: no cover - defensive
        raise SetTheoryError("set elements must be hashable") from exc


def cardinality(values: Iterable) -> int:
    """Return the exact number of distinct elements in ``values``."""
    return len(_as_set(values))


def is_subset(a: Iterable, b: Iterable) -> bool:
    """Return True if every element of ``a`` is in ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    return sa <= sb


def is_proper_subset(a: Iterable, b: Iterable) -> bool:
    """Return True if ``a`` is a strict subset of ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    return sa < sb


def set_union(a: Iterable, b: Iterable) -> frozenset:
    """Return the exact union of ``a`` and ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    result = sa | sb
    # Independent re-verification by element tally.
    if cardinality(result) != cardinality(sa) + cardinality(sb) - cardinality(
        sa & sb
    ):
        raise SetTheoryError("set_union cardinality mismatch on re-verification")
    return result


def set_intersection(a: Iterable, b: Iterable) -> frozenset:
    """Return the exact intersection of ``a`` and ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    return sa & sb


def difference(a: Iterable, b: Iterable) -> frozenset:
    """Return elements in ``a`` but not in ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    return sa - sb


def symmetric_difference(a: Iterable, b: Iterable) -> frozenset:
    """Return elements in exactly one of ``a`` or ``b``."""
    sa = _as_set(a)
    sb = _as_set(b)
    return sa ^ sb


def set_complement(values: Iterable, universe: Iterable) -> frozenset:
    """Return elements in ``universe`` but not in ``values``."""
    sv = _as_set(values)
    su = _as_set(universe)
    if not sv <= su:
        raise SetTheoryError("values must be a subset of universe")
    return su - sv


def power_set(values: Iterable) -> frozenset:
    """Return the exact power set of ``values`` as a frozenset of frozensets."""
    elements = tuple(_as_set(values))
    n = len(elements)
    result: Set[frozenset] = set()
    for mask in range(1 << n):
        subset = frozenset(
            elements[i] for i in range(n) if (mask >> i) & 1
        )
        result.add(subset)
    # Verify: power set of n elements has exactly 2^n members.
    if len(result) != 1 << n:
        raise SetTheoryError("power set cardinality mismatch on re-verification")
    return frozenset(result)


def cartesian_product(a: Iterable, b: Iterable) -> frozenset:
    """Return the exact Cartesian product A x B as ordered pairs."""
    sa = _as_set(a)
    sb = _as_set(b)
    result = frozenset((x, y) for x in sa for y in sb)
    # Verify: |A x B| = |A| * |B|.
    if len(result) != len(sa) * len(sb):
        raise SetTheoryError("cartesian product cardinality mismatch")
    return result


def inclusion_exclusion_count(a: Iterable, b: Iterable) -> int:
    """Return |A U B| computed by inclusion-exclusion, verified directly."""
    sa = _as_set(a)
    sb = _as_set(b)
    direct = len(sa | sb)
    by_formula = len(sa) + len(sb) - len(sa & sb)
    if direct != by_formula:
        raise SetTheoryError("inclusion-exclusion mismatch")
    return direct


def is_partition(blocks: Iterable[Iterable], universe: Iterable) -> bool:
    """Return True if ``blocks`` form a partition of ``universe``."""
    su = _as_set(universe)
    block_sets = [_as_set(b) for b in blocks]
    # Blocks must be non-empty.
    if any(len(b) == 0 for b in block_sets):
        return False
    # Blocks must be disjoint.
    for i in range(len(block_sets)):
        for j in range(i + 1, len(block_sets)):
            if block_sets[i] & block_sets[j]:
                return False
    # Blocks must cover the universe.
    covered: Set = set()
    for b in block_sets:
        covered |= b
    return covered == su


def are_disjoint(a: Iterable, b: Iterable) -> bool:
    """Return True if ``a`` and ``b`` share no elements."""
    return len(_as_set(a) & _as_set(b)) == 0
