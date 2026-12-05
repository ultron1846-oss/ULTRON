"""Exact linear algebra over the rationals.

Every entry in this module is a :class:`fractions.Fraction`. There is no float
anywhere in it, and that is a deliberate position rather than an oversight: a
determinant printed as ``0.9999999999999998`` is a wrong answer that happens to
look right, and a solver that returns ``x = 0.9999999`` for ``x = 1`` has failed
at the only thing ULTRON's verification layer promises.

Why this exists
---------------

`ultron_core` already covers 2x2 matrices, with four hand-written coefficient
formulas per topic in :mod:`ultron_core.data_generation`. Those do not
generalise. The determinant of a general matrix is best computed by elimination,
not by expanding a sum over permutations; a 5x5 inverse has no closed form worth
typing; and a linear system of three unknowns has no 2x2 special case at all.
This module supplies the general case, so that a new matrix topic needs a
generator, not a new formula.

The three hazards
-----------------

**Entry growth.** Exact arithmetic grows numerators and denominators at every
operation. Two 64-bit integers multiply to a 128-bit product; a few hundred
elimination steps on an integer matrix can reach thousands of bits per entry.
Two defences: :meth:`Matrix.determinant` uses Bareiss fraction-free elimination
when the entries are integers, keeping intermediates at the size of the minors
rather than the size of their quotients; and every entry is checked against a
bit-length budget so the failure mode is a clean exception rather than a stall.

**Silent shape errors.** A ragged grid, a float entry, a right-hand side of the
wrong length: each is refused at construction with the specific mismatch named.

**Rank by assumption.** :meth:`Matrix.rref` returns the pivot columns it actually
found, and :meth:`Matrix.rank` is the length of that list. No caller has to trust
a parallel code path that might disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence

__all__ = [
    "MAX_BITS",
    "MAX_DIMENSION",
    "evaluate_polynomial",
    "rational_roots",
    "LinearAlgebraError",
    "ShapeError",
    "SingularMatrixError",
    "Matrix",
    "RREFResult",
    "SolutionReport",
    "identity",
    "zero",
    "determinant",
    "inverse",
    "solve",
    "check_determinant",
    "check_inverse",
    "check_solution",
]

#: Largest dimension this module will build. Exact elimination is cubic in the
#: dimension with non-constant entry size, so beyond this the per-entry cost
#: stops being worth the exactness for a training-data generator.
MAX_DIMENSION = 12

#: Largest permitted numerator or denominator width, in bits.
MAX_BITS = 1 << 16


class LinearAlgebraError(ValueError):
    """Base class for every refusal raised by this module."""


class ShapeError(LinearAlgebraError):
    """Raised when matrix shapes do not line up.

    Named for shape rather than dimension on purpose: a *dimension* error belongs
    to physical units, and the two must not share a name in the single-file core
    where both modules live in one namespace.
    """


class SingularMatrixError(LinearAlgebraError):
    """Raised when an operation needs an inverse that does not exist."""


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def _exact(value, *, where: str = "entry") -> Fraction:
    """Coerce to Fraction, refusing anything that would lose information.

    ``bool`` is rejected even though it subclasses ``int``: a matrix built from
    flags is a caller bug. ``float`` is rejected because a binary float almost
    never equals the decimal the author wrote, so accepting one silently changes
    the value.
    """
    if isinstance(value, bool):
        raise TypeError(f"{where} must be a number, not a bool")
    if isinstance(value, Fraction):
        candidate = value
    elif isinstance(value, int):
        candidate = Fraction(value)
    elif isinstance(value, float):
        raise TypeError(
            f"{where} must be an int or Fraction, not a float; "
            "write Fraction(value) so the conversion is visible"
        )
    else:
        raise TypeError(f"{where} must be an int or Fraction, got {type(value).__name__}")
    if (candidate.numerator.bit_length() > MAX_BITS
            or candidate.denominator.bit_length() > MAX_BITS):
        raise LinearAlgebraError(f"{where} exceeds the {MAX_BITS}-bit entry budget")
    return candidate


def _dimension(value, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    if value > MAX_DIMENSION:
        raise ValueError(f"{name} must not exceed {MAX_DIMENSION}")
    return value


# --------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RREFResult:
    """A reduced row echelon form together with what was found computing it."""

    matrix: "Matrix"
    pivots: tuple[int, ...]
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.matrix, Matrix):
            raise TypeError("matrix must be a Matrix")
        if tuple(sorted(set(self.pivots))) != tuple(self.pivots):
            raise ValueError("pivots must be strictly increasing")
        if self.rank != len(self.pivots):
            raise ValueError("rank must equal the number of pivot columns")

    @property
    def free_columns(self) -> tuple[int, ...]:
        return tuple(c for c in range(self.matrix.cols) if c not in self.pivots)


@dataclass(frozen=True)
class SolutionReport:
    """The outcome of solving ``A x = b``.

    ``status`` is one of ``"unique"``, ``"inconsistent"`` or
    ``"underdetermined"``. Collapsing the last two into "singular" would throw
    away the difference between *no* solutions and *infinitely many*, which is
    exactly the distinction a caller needs in order to explain the answer.

    ``particular`` is one solution whenever one exists; for an underdetermined
    system it is the solution with every free variable set to zero.
    """

    status: str
    particular: tuple[Fraction, ...] | None
    nullspace: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        if self.status not in ("unique", "inconsistent", "underdetermined"):
            raise ValueError("status must be unique, inconsistent or underdetermined")
        if self.status == "inconsistent" and (self.particular is not None or self.nullspace):
            raise ValueError("an inconsistent system has no solution to report")
        if self.status == "unique" and self.nullspace:
            raise ValueError("a unique solution has no free directions")

    @property
    def has_solution(self) -> bool:
        return self.status != "inconsistent"


# --------------------------------------------------------------------------- #
# the matrix
# --------------------------------------------------------------------------- #


class Matrix:
    """An immutable matrix of rational entries.

    Construction refuses ragged rows, floats, booleans, and oversized
    dimensions rather than repairing them; a silently repaired matrix is a wrong
    answer waiting to happen. Entries are stored row-major in one flat tuple and
    indexed as ``matrix[row, column]``.
    """

    __slots__ = ("_rows", "_cols", "_data")

    def __init__(self, rows: Iterable[Iterable] = ()) -> None:
        if isinstance(rows, (str, bytes)):
            raise TypeError("rows must be a sequence of sequences of numbers")
        grid: list[list[Fraction]] = []
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise TypeError("each row must be a sequence of numbers")
            try:
                entries = list(row)
            except TypeError as error:
                raise TypeError("each row must be a sequence of numbers") from error
            grid.append([_exact(value) for value in entries])
        width = len(grid[0]) if grid else 0
        if any(len(row) != width for row in grid):
            raise ShapeError("all rows must have the same length")
        _dimension(len(grid), name="rows")
        _dimension(width, name="columns")
        object.__setattr__(self, "_rows", len(grid))
        object.__setattr__(self, "_cols", width)
        object.__setattr__(self, "_data", tuple(entry for row in grid for entry in row))

    # -- protocol ---------------------------------------------------------- #

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def shape(self) -> tuple[int, int]:
        return (self._rows, self._cols)

    def __setattr__(self, name, value):
        """A Matrix never changes after construction, and that is enforced.

        ``__slots__`` alone only removes the instance dict; it still lets a slot
        be rebound. Callers rely on a matrix staying what it was when it was
        hashed or stored.
        """
        raise AttributeError("Matrix is immutable")

    def __len__(self) -> int:
        return self._rows

    def __iter__(self):
        for index in range(self._rows):
            yield self.row(index)

    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            return self.row(key)
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("index must be an int row or a (row, column) pair")
        row, column = key
        if isinstance(row, bool) or isinstance(column, bool):
            raise TypeError("indices must be integers")
        if not isinstance(row, int) or not isinstance(column, int):
            raise TypeError("indices must be integers")
        if not 0 <= row < self._rows or not 0 <= column < self._cols:
            raise IndexError("index out of range")
        return self._data[row * self._cols + column]

    def row(self, index: int) -> tuple[Fraction, ...]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("row index must be an integer")
        if not 0 <= index < self._rows:
            raise IndexError("row index out of range")
        start = index * self._cols
        return self._data[start:start + self._cols]

    def column(self, index: int) -> tuple[Fraction, ...]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("column index must be an integer")
        if not 0 <= index < self._cols:
            raise IndexError("column index out of range")
        return tuple(self._data[r * self._cols + index] for r in range(self._rows))

    def to_list(self) -> list[list[Fraction]]:
        return [list(self.row(index)) for index in range(self._rows)]

    def __eq__(self, other) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.shape == other.shape and self._data == other._data

    def __hash__(self) -> int:
        return hash((self._rows, self._cols, self._data))

    def __repr__(self) -> str:
        return f"Matrix({self.to_list()!r})"

    def _check_budget(self) -> None:
        for entry in self._data:
            if (entry.numerator.bit_length() > MAX_BITS
                    or entry.denominator.bit_length() > MAX_BITS):
                raise LinearAlgebraError(
                    f"an entry exceeded the {MAX_BITS}-bit budget; exact arithmetic "
                    "grew faster than this module can absorb"
                )

    # -- predicates -------------------------------------------------------- #

    @property
    def is_square(self) -> bool:
        return self._rows == self._cols

    def is_zero(self) -> bool:
        return all(entry == 0 for entry in self._data)

    def is_identity(self) -> bool:
        return self.is_square and all(
            self[i, j] == (1 if i == j else 0)
            for i in range(self._rows) for j in range(self._cols)
        )

    def is_symmetric(self) -> bool:
        return self.is_square and all(
            self[i, j] == self[j, i]
            for i in range(self._rows) for j in range(i + 1, self._cols)
        )

    # -- arithmetic -------------------------------------------------------- #

    def _same_shape(self, other, *, operation: str) -> "Matrix":
        if not isinstance(other, Matrix):
            raise TypeError(f"{operation} needs a Matrix")
        if self.shape != other.shape:
            raise ShapeError(
                f"{operation} needs equal shapes, got {self.shape} and {other.shape}"
            )
        return other

    def __add__(self, other) -> "Matrix":
        other = self._same_shape(other, operation="addition")
        return Matrix([
            [self[i, j] + other[i, j] for j in range(self._cols)]
            for i in range(self._rows)
        ])

    def __sub__(self, other) -> "Matrix":
        other = self._same_shape(other, operation="subtraction")
        return Matrix([
            [self[i, j] - other[i, j] for j in range(self._cols)]
            for i in range(self._rows)
        ])

    def __neg__(self) -> "Matrix":
        return Matrix([[-entry for entry in self.row(index)] for index in range(self._rows)])

    def scale(self, factor) -> "Matrix":
        factor = _exact(factor, where="scale factor")
        return Matrix([[entry * factor for entry in self.row(index)]
                       for index in range(self._rows)])

    def __mul__(self, other):
        if isinstance(other, Matrix):
            raise TypeError("use @ or matmul() for a matrix product")
        return self.scale(other)

    __rmul__ = __mul__

    def matmul(self, other: "Matrix") -> "Matrix":
        if not isinstance(other, Matrix):
            raise TypeError("matmul needs a Matrix")
        if self._cols != other._rows:
            raise ShapeError(
                f"cannot multiply {self.shape} by {other.shape}: {self._cols} != {other._rows}"
            )
        result = []
        for index in range(self._rows):
            left = self.row(index)
            result.append([
                sum((left[k] * other[k, j] for k in range(self._cols) if left[k]),
                    Fraction(0))
                for j in range(other._cols)
            ])
        return Matrix(result)

    def __matmul__(self, other: "Matrix") -> "Matrix":
        return self.matmul(other)

    def power(self, exponent: int) -> "Matrix":
        """Matrix power by repeated squaring; the exponent is a non-negative integer."""
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            raise TypeError("exponent must be an integer")
        if exponent < 0:
            raise ValueError("invert first, then raise to a positive power")
        if not self.is_square:
            raise ShapeError("only square matrices have powers")
        result, base = identity(self._rows), self
        while exponent:
            if exponent & 1:
                result = result.matmul(base)
            exponent >>= 1
            if exponent:
                base = base.matmul(base)
        return result

    def transpose(self) -> "Matrix":
        return Matrix([[self[i, j] for i in range(self._rows)] for j in range(self._cols)])

    def trace(self) -> Fraction:
        if not self.is_square:
            raise ShapeError("trace is defined for square matrices only")
        return sum((self[i, i] for i in range(self._rows)), Fraction(0))

    # -- echelon form ------------------------------------------------------ #

    def rref(self) -> RREFResult:
        """Reduced row echelon form by Gauss-Jordan elimination.

        Pivoting is deterministic: the first nonzero entry in the column, lowest
        row index. There is no numerical stability argument to make, because the
        arithmetic is exact and every pivot is either zero or nonzero for good.
        """
        work = [list(self.row(index)) for index in range(self._rows)]
        pivots: list[int] = []
        pivot_row = 0
        for column in range(self._cols):
            if pivot_row >= self._rows:
                break
            chosen = next((r for r in range(pivot_row, self._rows)
                           if work[r][column] != 0), None)
            if chosen is None:
                continue
            if chosen != pivot_row:
                work[pivot_row], work[chosen] = work[chosen], work[pivot_row]
            pivot = work[pivot_row][column]
            if pivot != 1:
                work[pivot_row] = [entry / pivot for entry in work[pivot_row]]
            for other in range(self._rows):
                if other == pivot_row:
                    continue
                factor = work[other][column]
                if factor:
                    work[other] = [current - factor * base
                                   for current, base in zip(work[other], work[pivot_row])]
            pivots.append(column)
            pivot_row += 1
        reduced = Matrix(work)
        reduced._check_budget()
        return RREFResult(matrix=reduced, pivots=tuple(pivots), rank=len(pivots))

    def rank(self) -> int:
        return self.rref().rank

    def nullspace_basis(self) -> tuple[tuple[Fraction, ...], ...]:
        """A canonical basis for ``{x : A x = 0}``, one vector per free column.

        Each vector sets its own free variable to 1 and every other free
        variable to 0, which makes the basis reproducible rather than merely
        correct.
        """
        reduced = self.rref()
        free = reduced.free_columns
        if not free:
            return ()
        form = reduced.matrix
        basis = []
        for chosen in free:
            vector = [Fraction(0)] * self._cols
            vector[chosen] = Fraction(1)
            for row_index, pivot in enumerate(reduced.pivots):
                vector[pivot] = -form[row_index, chosen]
            basis.append(tuple(vector))
        return tuple(basis)

    # -- determinant ------------------------------------------------------- #

    def determinant(self) -> Fraction:
        """Exact determinant.

        Integer matrices go through Bareiss fraction-free elimination, which
        divides by the previous pivot at each step - exact by construction,
        because that quotient is the corresponding minor. Rational matrices are
        rescaled to integers by a common denominator and the result divided back
        out, which is the same algorithm plus one multiplication.
        """
        if not self.is_square:
            raise ShapeError("determinant is defined for square matrices only")
        size = self._rows
        if size == 0:
            # The empty product convention: det() = 1 keeps det(AB) = det(A)det(B).
            return Fraction(1)
        if size == 1:
            return self._data[0]
        if size == 2:
            return self._data[0] * self._data[3] - self._data[1] * self._data[2]

        common = 1
        for entry in self._data:
            common = common * entry.denominator // math.gcd(common, entry.denominator)
        if common.bit_length() > MAX_BITS // 8 or (common ** size).bit_length() > MAX_BITS:
            raise LinearAlgebraError(
                "rescaling to integer entries would exceed the entry budget"
            )
        scaled = [[int(entry * common) for entry in self.row(index)] for index in range(size)]
        return Fraction(_bareiss(scaled), common ** size)

    # -- inverse and solving ----------------------------------------------- #

    def inverse(self) -> "Matrix":
        """The two-sided inverse, or :class:`SingularMatrixError`."""
        if not self.is_square:
            raise ShapeError("only square matrices have inverses")
        size = self._rows
        if size == 0:
            raise ShapeError("the empty matrix has no inverse")
        augmented = [list(self.row(index))
                     + [Fraction(int(index == c)) for c in range(size)]
                     for index in range(size)]
        reduced = Matrix(augmented).rref()
        if reduced.rank != size or reduced.pivots != tuple(range(size)):
            raise SingularMatrixError("matrix is singular and has no inverse")
        result = Matrix([list(reduced.matrix.row(index)[size:]) for index in range(size)])
        result._check_budget()
        return result

    def solve_report(self, rhs) -> SolutionReport:
        """Solve ``A x = b`` exactly, reporting which of three cases holds."""
        vector = self._coerce_rhs(rhs)
        augmented = [list(self.row(index)) + [vector[index]] for index in range(self._rows)]
        reduced = Matrix(augmented).rref()
        for row_index in range(reduced.matrix.rows):
            row = reduced.matrix.row(row_index)
            if all(row[c] == 0 for c in range(self._cols)) and row[-1] != 0:
                return SolutionReport("inconsistent", None, ())
        pivots = [pivot for pivot in reduced.pivots if pivot < self._cols]
        particular = [Fraction(0)] * self._cols
        for row_index, pivot in enumerate(pivots):
            particular[pivot] = reduced.matrix[row_index, self._cols]
        if len(pivots) == self._cols:
            return SolutionReport("unique", tuple(particular), ())
        return SolutionReport("underdetermined", tuple(particular), self.nullspace_basis())

    def solve(self, rhs) -> tuple[Fraction, ...]:
        """The unique solution of ``A x = b``; raises when there is not exactly one."""
        report = self.solve_report(rhs)
        if report.status == "inconsistent":
            raise SingularMatrixError("system is inconsistent: no solution exists")
        if report.status == "underdetermined":
            raise SingularMatrixError(
                f"system has {len(report.nullspace)} free directions; no unique solution"
            )
        return report.particular

    def _coerce_rhs(self, rhs) -> tuple[Fraction, ...]:
        if isinstance(rhs, Matrix):
            if rhs.cols != 1:
                raise ShapeError("right-hand side matrix must have one column")
            if rhs.rows != self._rows:
                raise ShapeError(
                    f"right-hand side has {rhs.rows} rows, matrix has {self._rows}"
                )
            return tuple(rhs.column(0))
        if isinstance(rhs, (str, bytes)):
            raise TypeError("right-hand side must be a sequence of numbers")
        try:
            entries = list(rhs)
        except TypeError as error:
            raise TypeError("right-hand side must be a sequence of numbers") from error
        if len(entries) != self._rows:
            raise ShapeError(
                f"right-hand side has {len(entries)} entries, matrix has {self._rows} rows"
            )
        return tuple(_exact(value, where="right-hand side entry") for value in entries)

    # -- characteristic polynomial ----------------------------------------- #

    def characteristic_polynomial(self) -> tuple[Fraction, ...]:
        """Coefficients of ``det(x I - A)``, constant term first, leading term 1.

        Leverrier's recurrence builds the coefficients from traces of powers of
        A, which needs no symbolic determinant and stays exact at every step.
        """
        if not self.is_square:
            raise ShapeError("characteristic polynomial needs a square matrix")
        size = self._rows
        coefficients = [Fraction(1)]
        auxiliary = identity(size)
        for k in range(1, size + 1):
            auxiliary = self.matmul(auxiliary)
            coefficient = -auxiliary.trace() / k
            coefficients.append(coefficient)
            auxiliary = auxiliary + identity(size).scale(coefficient)
        coefficients.reverse()
        return tuple(coefficients)

    def rational_eigenvalues(self) -> tuple[Fraction, ...]:
        """Rational eigenvalues in ascending order, with multiplicity.

        Only rational roots are returned. An irrational or complex eigenvalue is
        absent from the result rather than approximated, because this module
        never reports a number it cannot represent exactly.
        """
        return rational_roots(self.characteristic_polynomial())


def _bareiss(matrix: list[list[int]]) -> int:
    """Bareiss fraction-free elimination for an integer matrix.

    At step k every entry is divided by the previous pivot. That division is
    exact by construction - the value is the corresponding minor - so the
    running entries stay at the size of minors instead of the size of
    successive quotients.
    """
    size = len(matrix)
    if size == 0:
        return 1
    work = [row[:] for row in matrix]
    sign = 1
    previous = 1
    for k in range(size - 1):
        if work[k][k] == 0:
            swap = next((r for r in range(k + 1, size) if work[r][k] != 0), None)
            if swap is None:
                return 0
            work[k], work[swap] = work[swap], work[k]
            sign = -sign
        pivot = work[k][k]
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                work[i][j] = (work[i][j] * pivot - work[i][k] * work[k][j]) // previous
        previous = pivot
        for i in range(k + 1, size):
            work[i][k] = 0
    return sign * work[size - 1][size - 1]


# --------------------------------------------------------------------------- #
# roots of a rational polynomial
# --------------------------------------------------------------------------- #


def evaluate_polynomial(coefficients: Sequence[Fraction], point) -> Fraction:
    """Horner evaluation of a polynomial given constant-term first."""
    point = _exact(point, where="evaluation point")
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total * point + coefficient
    return total


def rational_roots(coefficients: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Every rational root with multiplicity, in ascending order.

    Candidates come from the rational root theorem applied after clearing
    denominators: a root ``p/q`` in lowest terms has ``p`` dividing the constant
    term and ``q`` dividing the leading coefficient. Deflation then repeats the
    search on the quotient, which is how multiplicity is found.
    """
    entries = [_exact(value, where="coefficient") for value in coefficients]
    if not entries:
        raise ValueError("a polynomial needs at least one coefficient")
    while len(entries) > 1 and entries[-1] == 0:
        entries.pop()
    if len(entries) <= 1:
        return ()
    roots: list[Fraction] = []
    while len(entries) > 1:
        if entries[0] == 0:
            roots.append(Fraction(0))
            entries = entries[1:]
            continue
        found = _first_rational_root(entries)
        if found is None:
            break
        entries = _deflate(entries, found)
        roots.append(found)
    return tuple(sorted(roots))


def _clear_denominators(coefficients: Sequence[Fraction]) -> list[int] | None:
    common = 1
    for entry in coefficients:
        common = common * entry.denominator // math.gcd(common, entry.denominator)
    if common.bit_length() > 512:
        return None
    return [int(entry * common) for entry in coefficients]


def _divisors(value: int) -> list[int]:
    if value == 0:
        return [0]
    found: list[int] = []
    limit = math.isqrt(value)
    for candidate in range(1, limit + 1):
        if value % candidate == 0:
            found.append(candidate)
            if candidate != value // candidate:
                found.append(value // candidate)
    return sorted(found)


def _first_rational_root(coefficients: Sequence[Fraction]) -> Fraction | None:
    integer_form = _clear_denominators(coefficients)
    if integer_form is None:
        return None
    leading, constant = integer_form[-1], integer_form[0]
    if leading == 0:
        return None
    candidates: set[Fraction] = set()
    for numerator in _divisors(abs(constant)):
        for denominator in _divisors(abs(leading)):
            candidates.add(Fraction(numerator, denominator))
            candidates.add(Fraction(-numerator, denominator))
    for candidate in sorted(candidates):
        if evaluate_polynomial(coefficients, candidate) == 0:
            return candidate
    return None


def _deflate(coefficients: Sequence[Fraction], root: Fraction) -> list[Fraction]:
    """Exact synthetic division by ``(x - root)``, returning the quotient."""
    degree = len(coefficients) - 1
    quotient = [Fraction(0)] * degree
    carry = coefficients[-1]
    for index in range(degree, 0, -1):
        quotient[index - 1] = carry
        carry = coefficients[index - 1] + carry * root
    if carry != 0:
        raise LinearAlgebraError("deflation attempted with a non-root")
    return quotient


# --------------------------------------------------------------------------- #
# constructors and conveniences
# --------------------------------------------------------------------------- #


def identity(size: int) -> Matrix:
    size = _dimension(size, name="size")
    return Matrix([[Fraction(int(r == c)) for c in range(size)] for r in range(size)])


def zero(rows: int, cols: int) -> Matrix:
    rows = _dimension(rows, name="rows")
    cols = _dimension(cols, name="columns")
    return Matrix([[Fraction(0)] * cols for _ in range(rows)])


def _as_matrix(value) -> Matrix:
    if isinstance(value, Matrix):
        return value
    if isinstance(value, (str, bytes)):
        raise TypeError("expected a Matrix or a grid of numbers")
    return Matrix(value)


def determinant(matrix) -> Fraction:
    return _as_matrix(matrix).determinant()


def inverse(matrix) -> Matrix:
    return _as_matrix(matrix).inverse()


def solve(matrix, rhs) -> tuple[Fraction, ...]:
    return _as_matrix(matrix).solve(rhs)


# --------------------------------------------------------------------------- #
# checking an answer the module did not produce
# --------------------------------------------------------------------------- #


def check_determinant(matrix, claimed) -> Fraction:
    """Return the true determinant, refusing a claim that disagrees with it."""
    truth = _as_matrix(matrix).determinant()
    claimed = _exact(claimed, where="claimed determinant")
    if claimed != truth:
        raise LinearAlgebraError(f"claimed determinant {claimed} is not {truth}")
    return truth


def check_inverse(matrix, candidate) -> Matrix:
    """Check both products against the identity, returning the candidate.

    Both sides are checked because the arithmetic is cheap and one-sided checks
    accept left inverses that are not inverses.
    """
    source = _as_matrix(matrix)
    candidate = _as_matrix(candidate)
    if not source.is_square:
        raise ShapeError("only square matrices have two-sided inverses")
    if candidate.shape != source.shape:
        raise ShapeError(
            f"candidate shape {candidate.shape} does not match {source.shape}"
        )
    if not (source.matmul(candidate).is_identity() and candidate.matmul(source).is_identity()):
        raise LinearAlgebraError("candidate is not an inverse: M C != I or C M != I")
    return candidate


def check_solution(matrix, rhs, candidate) -> tuple[Fraction, ...]:
    """Check ``A x == b`` exactly and return ``x``."""
    source = _as_matrix(matrix)
    vector = source._coerce_rhs(rhs)
    values = source._coerce_rhs(candidate)
    if len(values) != source.cols:
        raise ShapeError(
            f"candidate has {len(values)} entries, matrix has {source.cols} columns"
        )
    product = tuple(
        sum((source[r, c] * values[c] for c in range(source.cols)), Fraction(0))
        for r in range(source.rows)
    )
    if product != vector:
        raise LinearAlgebraError("candidate does not satisfy A x = b")
    return values
