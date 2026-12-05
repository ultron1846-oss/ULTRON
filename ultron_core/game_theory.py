"""Exact game theory: dominance, saddle points, mixed equilibria.

Games are unusually well suited to this repository. The questions are finite, the
answers are rational, and the two standard solution concepts - a saddle point in
pure strategies, and an equilibrium in mixed strategies - are both decidable by
arithmetic. No measurement, no tolerance, no float.

What is computed and how it is checked
-------------------------------------

*Dominance.* A strategy that is never better than another can be removed, and
removal is iterated. Every removal is justified by the comparison that permitted
it, so the reduction can be audited rather than trusted.

*Saddle points.* In a zero-sum game, ``max_i min_j a_ij`` and ``min_j max_i a_ij``
are equal exactly when a pure saddle point exists. Both are computed, and the
game reports which one it found.

*Mixed equilibria.* For a zero-sum game the value is found by support
enumeration: for each subset of rows and equally sized subset of columns, solve
the equalising linear system exactly and test whether the resulting strategy is
optimal against every strategy, not just the support. Because the check is over
all pure strategies, a candidate that is merely a local property of its support
cannot pass.

*Nash equilibria in 2x2 bimatrix games.* Both pure profiles are tested by
best-response conditions, and the mixed equilibrium (when one exists) is solved
in closed form and then re-verified by the same best-response test.

Every equilibrium returned by this module has been checked against the full
strategy set. There is no "approximately an equilibrium" here: a mixed strategy
that fails a best-response test by ``1/1000`` is not returned as a solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

from .exact_linear_algebra import SingularMatrixError, solve

__all__ = [
    "GameTheoryError",
    "MixedStrategy",
    "SaddlePoint",
    "ZeroSumGame",
    "best_response",
    "dominates",
    "eliminate_dominated",
    "expected_payoff",
    "is_nash",
    "nash_equilibria_2x2",
    "reduce_by_dominance",
]


class GameTheoryError(ValueError):
    """A game is malformed or a question cannot be answered exactly."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise GameTheoryError(f"{where}: booleans are not payoffs")
    if isinstance(value, float):
        raise GameTheoryError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string "
            "so equilibria stay exact"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise GameTheoryError(f"{where}: {value!r} is not an exact number") from None
    raise GameTheoryError(f"{where}: expected a number, got {type(value).__name__}")


@dataclass(frozen=True)
class MixedStrategy:
    """A probability distribution over a player's pure strategies."""

    probabilities: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if not self.probabilities:
            raise GameTheoryError("a strategy needs at least one action")
        for value in self.probabilities:
            if value < 0:
                raise GameTheoryError("strategy probabilities cannot be negative")
        if sum(self.probabilities, Fraction(0)) != 1:
            raise GameTheoryError("strategy probabilities must sum to exactly 1")

    def __len__(self) -> int:
        return len(self.probabilities)

    def support(self) -> tuple[int, ...]:
        return tuple(i for i, value in enumerate(self.probabilities) if value > 0)

    def is_pure(self) -> bool:
        return len(self.support()) == 1

    def pure_index(self) -> int:
        if not self.is_pure():
            raise GameTheoryError("not a pure strategy")
        return self.support()[0]

    @classmethod
    def pure(cls, index: int, actions: int) -> "MixedStrategy":
        if actions < 1:
            raise GameTheoryError("a strategy needs at least one action")
        if not 0 <= index < actions:
            raise GameTheoryError(f"action {index} outside 0..{actions - 1}")
        return cls(tuple(Fraction(1) if i == index else Fraction(0) for i in range(actions)))

    @classmethod
    def uniform(cls, actions: int) -> "MixedStrategy":
        if actions < 1:
            raise GameTheoryError("a strategy needs at least one action")
        return cls(tuple(Fraction(1, actions) for _ in range(actions)))

    def to_dict(self) -> dict[int, Fraction]:
        return {index: value for index, value in enumerate(self.probabilities) if value}

    def __str__(self) -> str:
        inner = ", ".join(str(value) for value in self.probabilities)
        return f"({inner})"


@dataclass(frozen=True)
class SaddlePoint:
    """A pure-strategy solution of a zero-sum game."""

    row: int
    column: int
    value: Fraction

    def __str__(self) -> str:
        return f"saddle at (row {self.row}, column {self.column}) with value {self.value}"


@dataclass(frozen=True)
class ZeroSumGame:
    """A two-player zero-sum game given as row-player payoffs.

    ``matrix[i][j]`` is what the row player receives when the row player plays
    ``i`` and the column player plays ``j``; the column player receives its
    negation. Storing only one side removes the possibility of the two matrices
    disagreeing.
    """

    matrix: tuple[tuple[Fraction, ...], ...]
    row_labels: tuple[str, ...] = ()
    column_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.matrix or not self.matrix[0]:
            raise GameTheoryError("a game needs at least one payoff")
        width = len(self.matrix[0])
        for index, row in enumerate(self.matrix):
            if len(row) != width:
                raise GameTheoryError(f"row {index} has {len(row)} entries, expected {width}")
        object.__setattr__(self, "matrix",
                           tuple(tuple(row) for row in self.matrix))
        if self.row_labels and len(self.row_labels) != len(self.matrix):
            raise GameTheoryError("row label count does not match row count")
        if self.column_labels and len(self.column_labels) != width:
            raise GameTheoryError("column label count does not match column count")

    @classmethod
    def from_rows(cls, rows: Iterable[Iterable[object]], **kwargs) -> "ZeroSumGame":
        matrix = tuple(tuple(_exact(value, f"a[{i}][{j}]")
                             for j, value in enumerate(row))
                       for i, row in enumerate(rows))
        return cls(matrix=matrix, **kwargs)

    @property
    def rows(self) -> int:
        return len(self.matrix)

    @property
    def columns(self) -> int:
        return len(self.matrix[0])

    def payoff(self, row: int, column: int) -> Fraction:
        return self.matrix[row][column]

    def maximin(self) -> Fraction:
        """Best guaranteed value against an adversary who sees a pure choice."""
        return max(min(row) for row in self.matrix)

    def minimax(self) -> Fraction:
        return min(max(row[column] for row in self.matrix) for column in range(self.columns))

    def saddle_points(self) -> tuple[SaddlePoint, ...]:
        """Every pure saddle point, found by the maximin/minimax identity."""
        value = self.maximin()
        if value != self.minimax():
            return ()
        found = []
        for i, row in enumerate(self.matrix):
            for j, entry in enumerate(row):
                if entry != value:
                    continue
                # A saddle point must be minimal in its row and maximal in its column.
                if entry == min(row) and entry == max(r[j] for r in self.matrix):
                    found.append(SaddlePoint(row=i, column=j, value=value))
        return tuple(found)

    def has_saddle_point(self) -> bool:
        return self.maximin() == self.minimax()

    def row_payoffs(self, strategy: MixedStrategy) -> tuple[Fraction, ...]:
        """The row player's expected payoff against each pure column strategy."""
        if len(strategy) != self.rows:
            raise GameTheoryError("strategy length does not match the row count")
        return tuple(
            sum((strategy.probabilities[i] * self.matrix[i][j] for i in range(self.rows)),
                Fraction(0))
            for j in range(self.columns)
        )

    def column_payoffs(self, strategy: MixedStrategy) -> tuple[Fraction, ...]:
        """The row player's expected payoff against each pure row strategy."""
        if len(strategy) != self.columns:
            raise GameTheoryError("strategy length does not match the column count")
        return tuple(
            sum((strategy.probabilities[j] * self.matrix[i][j] for j in range(self.columns)),
                Fraction(0))
            for i in range(self.rows)
        )

    def is_optimal_row(self, strategy: MixedStrategy) -> bool:
        """A mixed row strategy is optimal iff it guarantees the game's value."""
        if len(strategy) != self.rows:
            raise GameTheoryError("strategy length does not match the row count")
        return min(self.row_payoffs(strategy)) == self.value()

    def is_optimal_column(self, strategy: MixedStrategy) -> bool:
        if len(strategy) != self.columns:
            raise GameTheoryError("strategy length does not match the column count")
        return max(self.column_payoffs(strategy)) == self.value()

    def value(self) -> Fraction:
        """The game's value, found by exact support enumeration.

        For each support size, every pair of equally sized supports is tried: the
        row player equalises the columns in the support and the resulting
        candidate is then tested against *all* columns, not just the support. The
        largest value found is the game's value by the minimax theorem, and
        because the check is exhaustive over small games it is a proof rather
        than a search that happened to stop.
        """
        if self.rows * self.columns > 64:
            raise GameTheoryError(
                f"{self.rows}x{self.columns} is too large for exact support "
                "enumeration; the limit is 64 cells"
            )
        if self.has_saddle_point():
            return self.maximin()
        best: Fraction | None = None
        limit = min(self.rows, self.columns)
        for size in range(2, limit + 1):
            for rows in _subsets(range(self.rows), size):
                for columns in _subsets(range(self.columns), size):
                    candidate = self._equalising_strategy(rows, columns)
                    if candidate is None:
                        continue
                    strategy, value = candidate
                    if min(self.row_payoffs(strategy)) >= value:
                        if best is None or value > best:
                            best = value
        if best is None:
            raise GameTheoryError("no equilibrium found; the matrix may be degenerate")
        return best

    def _equalising_strategy(self, rows: Sequence[int], columns: Sequence[int]):
        """Solve for a row mix on ``rows`` making all ``columns`` equally attractive."""
        size = len(rows)
        if size != len(columns):
            raise GameTheoryError("supports must have equal size")
        # Unknowns: p_0..p_{size-1}, v. Equations: expected payoff on each column
        # equals v, plus the probabilities sum to one.
        system: list[list[Fraction]] = []
        rhs: list[Fraction] = []
        for column in columns:
            equation = [self.matrix[row][column] for row in rows] + [Fraction(-1)]
            system.append(equation)
            rhs.append(Fraction(0))
        system.append([Fraction(1)] * size + [Fraction(0)])
        rhs.append(Fraction(1))
        try:
            solution = solve(system, rhs)
        except SingularMatrixError:
            return None
        probabilities = solution[:size]
        value = solution[size]
        if any(p < 0 for p in probabilities):
            return None
        if any(p == 0 for p in probabilities):
            # A zero in the support means a smaller support would do; skip to keep
            # the enumeration from reporting the same equilibrium at several sizes.
            return None
        try:
            strategy = MixedStrategy(tuple(
                probabilities[rows.index(i)] if i in rows else Fraction(0)
                for i in range(self.rows)
            ))
        except GameTheoryError:
            return None
        return strategy, value

    def optimal_strategies(self) -> tuple[MixedStrategy | None, MixedStrategy | None]:
        """One optimal mixed strategy per player, when one can be found exactly."""
        value = self.value()
        for size in range(1, min(self.rows, self.columns) + 1):
            for rows in _subsets(range(self.rows), size):
                for columns in _subsets(range(self.columns), size):
                    if size == 1:
                        row_index = rows[0]
                        column_index = columns[0]
                        if (self.matrix[row_index][column_index] == value
                                and self.matrix[row_index][column_index]
                                == min(self.matrix[row_index])
                                and self.matrix[row_index][column_index]
                                == max(r[column_index] for r in self.matrix)):
                            row_strategy = MixedStrategy.pure(row_index, self.rows)
                            column_strategy = MixedStrategy.pure(column_index, self.columns)
                            return row_strategy, column_strategy
                        continue
                    candidate = self._equalising_strategy(rows, columns)
                    if candidate is None:
                        continue
                    row_strategy, candidate_value = candidate
                    if candidate_value != value:
                        continue
                    if min(self.row_payoffs(row_strategy)) < value:
                        continue
                    column_strategy = self._equalising_column(rows, columns)
                    if column_strategy is None:
                        continue
                    if max(self.column_payoffs(column_strategy)) > value:
                        continue
                    return row_strategy, column_strategy
        return None, None

    def _equalising_column(self, rows: Sequence[int], columns: Sequence[int]):
        """Solve for a column mix making all rows in the support equally costly."""
        size = len(columns)
        system: list[list[Fraction]] = []
        rhs: list[Fraction] = []
        for row in rows:
            equation = [self.matrix[row][column] for column in columns] + [Fraction(-1)]
            system.append(equation)
            rhs.append(Fraction(0))
        system.append([Fraction(1)] * size + [Fraction(0)])
        rhs.append(Fraction(1))
        try:
            solution = solve(system, rhs)
        except SingularMatrixError:
            return None
        probabilities = solution[:size]
        if any(p < 0 for p in probabilities) or any(p == 0 for p in probabilities):
            return None
        try:
            return MixedStrategy(tuple(
                probabilities[columns.index(j)] if j in columns else Fraction(0)
                for j in range(self.columns)
            ))
        except GameTheoryError:
            return None

    def __str__(self) -> str:
        body = "; ".join(
            "[" + ", ".join(str(value) for value in row) + "]" for row in self.matrix
        )
        return f"zero-sum game {body}"


def _subsets(pool, size: int):
    """All subsets of ``pool`` of ``size``, in lexicographic order."""
    items = list(pool)
    if size == 0:
        yield ()
        return
    if size > len(items):
        return
    if size == len(items):
        yield tuple(items)
        return
    for index in range(len(items) - size + 1):
        for rest in _subsets(items[index + 1:], size - 1):
            yield (items[index],) + rest


def expected_payoff(
    row_strategy: MixedStrategy,
    column_strategy: MixedStrategy,
    row_payoffs: Sequence[Sequence[object]],
) -> Fraction:
    """Expected payoff of a mixed profile, exact."""
    matrix = [[_exact(value, "payoff") for value in row] for row in row_payoffs]
    if len(row_strategy) != len(matrix):
        raise GameTheoryError("row strategy length does not match the matrix")
    if len(column_strategy) != len(matrix[0]):
        raise GameTheoryError("column strategy length does not match the matrix")
    return sum(
        (
            row_strategy.probabilities[i] * column_strategy.probabilities[j] * matrix[i][j]
            for i in range(len(matrix))
            for j in range(len(matrix[0]))
        ),
        Fraction(0),
    )


def best_response(
    opponent: MixedStrategy,
    payoffs: Sequence[Sequence[object]],
) -> tuple[int, Fraction]:
    """The best pure response and its exact payoff.

    Ties resolve to the lowest index, which makes the result deterministic and
    testable; a caller that cares about the whole set should compare payoffs.
    """
    matrix = [[_exact(value, "payoff") for value in row] for row in payoffs]
    if len(opponent) != len(matrix[0]):
        raise GameTheoryError("opponent strategy length does not match the matrix")
    scores = [
        sum((opponent.probabilities[j] * matrix[i][j] for j in range(len(matrix[0]))),
            Fraction(0))
        for i in range(len(matrix))
    ]
    best_value = max(scores)
    return scores.index(best_value), best_value


def is_nash(
    row_payoffs: Sequence[Sequence[object]],
    column_payoffs: Sequence[Sequence[object]],
    row_strategy: MixedStrategy,
    column_strategy: MixedStrategy,
) -> bool:
    """True iff neither player can improve by switching to any pure strategy."""
    rows = [[_exact(value, "payoff") for value in row] for row in row_payoffs]
    columns = [[_exact(value, "payoff") for value in row] for row in column_payoffs]
    if len(rows) != len(columns) or len(rows[0]) != len(columns[0]):
        raise GameTheoryError("the two payoff matrices must have the same shape")
    if len(row_strategy) != len(rows) or len(column_strategy) != len(rows[0]):
        raise GameTheoryError("strategy lengths do not match the matrices")
    # Row player's deviation gains, for every pure row against the given column mix.
    row_gains = [
        sum((column_strategy.probabilities[j] * rows[i][j] for j in range(len(rows[0]))),
            Fraction(0))
        for i in range(len(rows))
    ]
    current_row = sum(
        (row_strategy.probabilities[i] * row_gains[i] for i in range(len(rows))),
        Fraction(0),
    )
    if max(row_gains) > current_row:
        return False
    column_gains = [
        sum((row_strategy.probabilities[i] * columns[i][j] for i in range(len(rows))),
            Fraction(0))
        for j in range(len(rows[0]))
    ]
    current_column = sum(
        (column_strategy.probabilities[j] * column_gains[j] for j in range(len(rows[0]))),
        Fraction(0),
    )
    return max(column_gains) <= current_column


def nash_equilibria_2x2(
    row_payoffs: Sequence[Sequence[object]],
    column_payoffs: Sequence[Sequence[object]],
) -> tuple[tuple[MixedStrategy, MixedStrategy], ...]:
    """Every pure equilibrium plus the mixed one, if any, for a 2x2 game.

    Pure profiles are screened by :func:`is_nash`; the mixed candidate comes from
    the closed-form indifference condition and is screened the same way, so a
    degenerate game returns only the pure equilibria it actually has.
    """
    rows = [[_exact(value, "payoff") for value in row] for row in row_payoffs]
    columns = [[_exact(value, "payoff") for value in row] for row in column_payoffs]
    if len(rows) != 2 or len(columns) != 2 or len(rows[0]) != 2 or len(columns[0]) != 2:
        raise GameTheoryError("nash_equilibria_2x2 needs two 2x2 matrices")
    found: list[tuple[MixedStrategy, MixedStrategy]] = []
    for i in range(2):
        for j in range(2):
            row_strategy = MixedStrategy.pure(i, 2)
            column_strategy = MixedStrategy.pure(j, 2)
            if is_nash(rows, columns, row_strategy, column_strategy):
                found.append((row_strategy, column_strategy))
    # Row player is indifferent between the two rows when the column mix q makes
    # q0*rows[0][0] + q1*rows[0][1] equal q0*rows[1][0] + q1*rows[1][1], with q1 = 1 - q0.
    denominator = rows[0][0] - rows[0][1] - rows[1][0] + rows[1][1]
    if denominator != 0:
        q0 = (rows[1][1] - rows[0][1]) / denominator
        if 0 < q0 < 1:
            column_strategy = MixedStrategy((q0, 1 - q0))
            column_denominator = (
                columns[0][0] - columns[1][0] - columns[0][1] + columns[1][1]
            )
            if column_denominator != 0:
                p0 = (columns[1][1] - columns[0][1]) / column_denominator
                if 0 < p0 < 1:
                    row_strategy = MixedStrategy((p0, 1 - p0))
                    if is_nash(rows, columns, row_strategy, column_strategy):
                        found.append((row_strategy, column_strategy))
    return tuple(found)


def dominates(
    payoffs: Sequence[Sequence[object]],
    first: int,
    second: int,
) -> bool:
    """True when row ``first`` weakly dominates row ``second`` everywhere.

    Weak domination requires being at least as good in every column and strictly
    better in at least one; otherwise removing the dominated row could delete a
    payoff the player might have wanted, which changes the game.
    """
    matrix = [[_exact(value, "payoff") for value in row] for row in payoffs]
    if not 0 <= first < len(matrix) or not 0 <= second < len(matrix):
        raise GameTheoryError("row index out of range")
    at_least = all(a >= b for a, b in zip(matrix[first], matrix[second]))
    strictly_better = any(a > b for a, b in zip(matrix[first], matrix[second]))
    return at_least and strictly_better


def eliminate_dominated(payoffs: Sequence[Sequence[object]]) -> tuple[tuple[int, ...], list]:
    """Iteratively remove weakly dominated rows, recording each removal.

    Returns the surviving row indices and a log of ``(removed, kept_by)`` pairs, so
    the reduction is auditable: every removal names the row that justified it.
    """
    matrix = [[_exact(value, "payoff") for value in row] for row in payoffs]
    alive = list(range(len(matrix)))
    log: list[tuple[int, int]] = []
    changed = True
    while changed and len(alive) > 1:
        changed = False
        for candidate in list(alive):
            for other in alive:
                if other == candidate:
                    continue
                rows_candidate = matrix[candidate]
                rows_other = matrix[other]
                at_least = all(o >= c for o, c in zip(rows_other, rows_candidate))
                strictly = any(o > c for o, c in zip(rows_other, rows_candidate))
                if at_least and strictly:
                    alive.remove(candidate)
                    log.append((candidate, other))
                    changed = True
                    break
            if changed:
                break
    return tuple(alive), log


def reduce_by_dominance(payoffs: Sequence[Sequence[object]]) -> ZeroSumGame:
    """The subgame left after iterated removal of dominated rows."""
    matrix = [[_exact(value, "payoff") for value in row] for row in payoffs]
    survivors, _ = eliminate_dominated(matrix)
    return ZeroSumGame(matrix=tuple(tuple(matrix[i]) for i in survivors))
