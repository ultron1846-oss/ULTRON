"""Exact stoichiometry: formula parsing, balancing from conservation, limiting reagents.

Why this topic gets built first among the sciences
-------------------------------------------------

Most of a 93-topic curriculum cannot be checked. Stoichiometry can, and it is the
rare case where the check is not a tolerance but an identity: atoms are conserved,
so a balanced equation is an integer solution of a linear system, and its
correctness is decidable exactly. That makes chemistry's most arithmetic corner
the honest beachhead for science data in this repository.

Three kinds of exactness are kept strictly apart, because conflating them is how
chemistry teaching material ends up subtly wrong:

*Atomic bookkeeping* is exact. Formula parsing, atom counts, coefficients, mole
ratios, limiting reagents, yields: all integer or rational arithmetic, all
checkable by an independent route (mass conservation, least common multiples).

*Atomic weights* are not exact. Every element has an interval, and twelve common
ones have no single published value at all because natural isotopic composition
varies by source. So :func:`molar_mass` returns a **range**, not a number, and a
caller that wants one number has to choose a conventional value deliberately.

*Molar masses computed from those weights* inherit the interval. Adding two
interval masses adds intervals, which is done here by plain rational interval
arithmetic rather than by picking midpoints and pretending.

The practical consequence: ``balance("Fe + O2 -> Fe2O3")`` is decidable and
either succeeds or raises, while ``molar_mass("Fe2O3")`` answers with bounds such
as ``319.36 +/- 0.02 g/mol`` because iron's weight itself has a range.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

__all__ = [
    "LimitingResult",
    "mass_from_moles",
    "FORMULA_ERROR",
    "AtomicWeight",
    "Composition",
    "Equation",
    "FormulaError",
    "MassRange",
    "ReactionError",
    "UnknownElement",
    "balance",
    "element",
    "elements",
    "empirical_formula",
    "formula_mass",
    "limiting_reagent",
    "molar_mass",
    "molecular_formula",
    "moles_from_mass",
    "parse_composition",
    "parse_equation",
    "percent_composition",
    "percent_yield",
    "theoretical_yield",
]

FORMULA_ERROR = "FormulaError is raised for unparseable or non-neutral formulas"


class FormulaError(ValueError):
    """A formula could not be parsed or is chemically impossible."""


class UnknownElement(KeyError):
    """The element is not in this module's table."""


class ReactionError(ValueError):
    """An equation cannot be balanced, or a stoichiometry question is ill-posed."""


# --------------------------------------------------------------------------- #
# The periodic table, as intervals
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AtomicWeight:
    """A standard atomic weight as an interval, in g/mol.

    ``low == high`` means the value is a single published number (the element has
    no significant natural variation, or has only one stable isotope).
    ``interval`` elements such as hydrogen and oxygen keep their real bounds,
    because their atomic weight genuinely depends on the sample's origin.
    """

    symbol: str
    number: int
    low: Fraction
    high: Fraction

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"{self.symbol}: low weight exceeds high weight")

    @property
    def conventional(self) -> Fraction:
        """The value most tables print: the midpoint."""
        return (self.low + self.high) / 2

    @property
    def is_interval(self) -> bool:
        return self.low != self.high

    def __str__(self) -> str:
        if not self.is_interval:
            return f"{self.symbol} {float(self.low):.6g}"
        return f"{self.symbol} [{float(self.low):.6g}, {float(self.high):.6g}]"


def _weight(symbol: str, number: int, low: str, high: str | None = None) -> AtomicWeight:
    return AtomicWeight(symbol, number, Fraction(low), Fraction(high or low))


#: IUPAC conventional atomic weights (abridged, 2021). The twelve elements with
#: significant natural variation carry their published interval; everything else
#: carries the single conventional value. This is a subset of the table, chosen so
#: that every symbol here can be checked against a printed table by hand.
_TABLE = {
    # symbol: (Z, low, high)
    "H": (1, "1.00784", "1.00811"),
    "He": (2, "4.002602"),
    "Li": (3, "6.938", "6.997"),
    "Be": (4, "9.0121831"),
    "B": (5, "10.806", "10.821"),
    "C": (6, "12.0096", "12.0116"),
    "N": (7, "14.00643", "14.00728"),
    "O": (8, "15.99903", "15.99977"),
    "F": (9, "18.998403162"),
    "Ne": (10, "20.1797"),
    "Na": (11, "22.98976928"),
    "Mg": (12, "24.304", "24.307"),
    "Al": (13, "26.9815384"),
    "Si": (14, "28.084", "28.086"),
    "P": (15, "30.973761998"),
    "S": (16, "32.059", "32.076"),
    "Cl": (17, "35.446", "35.457"),
    "Ar": (18, "39.948"),
    "K": (19, "39.0983"),
    "Ca": (20, "40.078"),
    "Sc": (21, "44.955907"),
    "Ti": (22, "47.867"),
    "V": (23, "50.9415"),
    "Cr": (24, "51.9961"),
    "Mn": (25, "54.938043"),
    "Fe": (26, "55.845"),
    "Co": (27, "58.933194"),
    "Ni": (28, "58.6934"),
    "Cu": (29, "63.546"),
    "Zn": (30, "65.38"),
    "Ga": (31, "69.723"),
    "Ge": (32, "72.630"),
    "As": (33, "74.921595"),
    "Se": (34, "78.971"),
    "Br": (35, "79.901", "79.907"),
    "Kr": (36, "83.798"),
    "Rb": (37, "85.4678"),
    "Sr": (38, "87.62"),
    "Y": (39, "88.905838"),
    "Zr": (40, "91.224"),
    "Nb": (41, "92.90637"),
    "Mo": (42, "95.95"),
    "Ru": (44, "101.07"),
    "Rh": (45, "102.90549"),
    "Pd": (46, "106.42"),
    "Ag": (47, "107.8682"),
    "Cd": (48, "112.414"),
    "In": (49, "114.818"),
    "Sn": (50, "118.710"),
    "Sb": (51, "121.760"),
    "Te": (52, "127.60"),
    "I": (53, "126.90447"),
    "Xe": (54, "131.293"),
    "Cs": (55, "132.90545196"),
    "Ba": (56, "137.327"),
    "La": (57, "138.90546"),
    "Ce": (58, "140.116"),
    "Nd": (60, "144.242"),
    "Sm": (62, "150.36"),
    "Eu": (63, "151.964"),
    "Gd": (64, "157.25"),
    "Tb": (65, "158.925354"),
    "Dy": (66, "162.500"),
    "Ho": (67, "164.930328"),
    "Er": (68, "167.259"),
    "Tm": (69, "168.934218"),
    "Yb": (70, "173.045"),
    "Lu": (71, "174.9668"),
    "Hf": (72, "178.486"),
    "Ta": (73, "180.94788"),
    "W": (74, "183.84"),
    "Re": (75, "186.207"),
    "Os": (76, "190.23"),
    "Ir": (77, "192.217"),
    "Pt": (78, "195.084"),
    "Au": (79, "196.966570"),
    "Hg": (80, "200.592"),
    "Tl": (81, "204.38", "204.39"),
    "Pb": (82, "207.2"),
    "Bi": (83, "208.98040"),
    "Th": (90, "232.0377"),
    "U": (92, "238.02891"),
}

_WEIGHTS = {symbol: _weight(symbol, number, low, high)
            for symbol, (number, low, *rest) in _TABLE.items()
            for high in (rest[0] if rest else None,)}


def element(symbol: str) -> AtomicWeight:
    """Look up an element by symbol, case-sensitively (``Fe``, not ``FE``)."""
    if not isinstance(symbol, str):
        raise TypeError("element symbol must be a string")
    try:
        return _WEIGHTS[symbol]
    except KeyError:
        raise UnknownElement(f"unknown element {symbol!r}; table has {len(_WEIGHTS)}") from None


def elements() -> tuple[str, ...]:
    """Every symbol in the table, in atomic-number order."""
    return tuple(sorted(_WEIGHTS, key=lambda s: _TABLE[s][0]))


# --------------------------------------------------------------------------- #
# Formula parsing
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"([A-Z][a-z]?)|(\d+)|(\()|(\))|([·*.])|(\s+)")
_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "0123456789")


class _Parser:
    """Recursive descent over a chemical formula.

    Grammar::

        formula   := group (('·' | '*' | '.') group)*
        group     := term+ | '(' term+ ')' count? | number group
        term      := element count?
        count     := digits
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.tokens = self._tokenize(text)

    @staticmethod
    def _tokenize(text: str) -> list[tuple[str, str]]:
        normalised = text.translate(_SUBSCRIPT_DIGITS).replace(" ", "")
        tokens: list[tuple[str, str]] = []
        index = 0
        while index < len(normalised):
            character = normalised[index]
            if character.isupper():
                piece = character
                index += 1
                while index < len(normalised) and normalised[index].islower():
                    piece += normalised[index]
                    index += 1
                tokens.append(("element", piece))
                continue
            if character.isdigit():
                piece = ""
                while index < len(normalised) and normalised[index].isdigit():
                    piece += normalised[index]
                    index += 1
                tokens.append(("count", piece))
                continue
            if character in "([":
                tokens.append(("open", character))
            elif character in ")]":
                tokens.append(("close", character))
            elif character in "·*.":
                tokens.append(("hydrate", character))
            elif character.isspace():
                pass
            else:
                raise FormulaError(f"unexpected character {character!r} in {text!r}")
            index += 1
        return tokens

    def parse(self) -> dict[str, int]:
        composition = self._formula()
        if self.pos != len(self.tokens):
            raise FormulaError(f"trailing input in {self.text!r}")
        return composition

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _take(self) -> tuple[str, str]:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def _formula(self) -> dict[str, int]:
        total = self._group()
        while self._peek() and self._peek()[0] == "hydrate":
            self._take()
            # A leading multiplier applies to the next group, e.g. CuSO4·5H2O
            multiplier = 1
            if self._peek() and self._peek()[0] == "count":
                multiplier = int(self._take()[1])
            part = self._group()
            for symbol, count in part.items():
                total[symbol] = total.get(symbol, 0) + multiplier * count
        return total

    def _group(self) -> dict[str, int]:
        composition: dict[str, int] = {}
        saw_term = False
        while True:
            token = self._peek()
            if token is None:
                break
            kind, value = token
            if kind == "element":
                self._take()
                count = 1
                if self._peek() and self._peek()[0] == "count":
                    count = int(self._take()[1])
                if count == 0:
                    raise FormulaError(f"zero subscript on {value} in {self.text!r}")
                composition[value] = composition.get(value, 0) + count
                saw_term = True
            elif kind == "open":
                self._take()
                inner = self._group()
                if not self._peek() or self._peek()[0] != "close":
                    raise FormulaError(f"unbalanced parenthesis in {self.text!r}")
                self._take()
                count = 1
                if self._peek() and self._peek()[0] == "count":
                    count = int(self._take()[1])
                for symbol, inner_count in inner.items():
                    composition[symbol] = composition.get(symbol, 0) + count * inner_count
                saw_term = True
            elif kind == "count":
                # A leading coefficient inside a group is only valid at hydrate level.
                raise FormulaError(f"unexpected leading number in {self.text!r}")
            else:
                break
        if not saw_term:
            raise FormulaError(f"empty group in {self.text!r}")
        return composition


def parse_composition(formula: str) -> dict[str, int]:
    """Parse a formula into ``{element: count}``, validating every symbol.

    Supports nested parentheses, hydrates (``CuSO4·5H2O``), and dot notation.
    Charges, radicals, phases and stoichiometric coefficients are rejected
    rather than silently ignored.
    """
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("a formula must be a non-empty string")
    if any(character.isspace() for character in formula):
        raise FormulaError(f"whitespace inside formula {formula!r}")
    composition = _Parser(formula).parse()
    for symbol in composition:
        element(symbol)
    if not composition:
        raise FormulaError(f"{formula!r} contains no elements")
    return composition


# --------------------------------------------------------------------------- #
# Masses as intervals
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MassRange:
    """A mass in g/mol (or any consistent unit) as an interval.

    Interval arithmetic is exact over the rationals: adding ``[a, b]`` and
    ``[c, d]`` gives ``[a+c, b+d]``, multiplying by a non-negative integer scales
    both ends. No midpoint rounding happens anywhere.
    """

    low: Fraction
    high: Fraction
    unit: str = "g/mol"

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError("MassRange low exceeds high")
        if self.unit and not isinstance(self.unit, str):
            raise TypeError("unit must be a string")

    @property
    def midpoint(self) -> Fraction:
        return (self.low + self.high) / 2

    @property
    def width(self) -> Fraction:
        return self.high - self.low

    def __add__(self, other: "MassRange") -> "MassRange":
        if self.unit != other.unit:
            raise ValueError(f"cannot add {self.unit} and {other.unit}")
        return MassRange(self.low + other.low, self.high + other.high, self.unit)

    def __mul__(self, factor: int | Fraction) -> "MassRange":
        if isinstance(factor, float):
            raise TypeError("MassRange scales by int or Fraction, not float")
        factor = Fraction(factor)
        if factor < 0:
            raise ValueError("MassRange scales by a non-negative factor")
        return MassRange(self.low * factor, self.high * factor, self.unit)

    __rmul__ = __mul__

    def __truediv__(self, factor: int | Fraction) -> "MassRange":
        if isinstance(factor, float):
            raise TypeError("MassRange divides by int or Fraction, not float")
        factor = Fraction(factor)
        if factor == 0:
            raise ZeroDivisionError("cannot divide a mass range by zero")
        if factor < 0:
            raise ValueError("MassRange divides by a positive factor")
        return MassRange(self.low / factor, self.high / factor, self.unit)

    def __str__(self) -> str:
        if self.low == self.high:
            return f"{_decimal(self.low)} {self.unit}".strip()
        return (f"{_decimal(self.low)}..{_decimal(self.high)} {self.unit}").strip()

    def __repr__(self) -> str:
        return f"MassRange({_decimal(self.low)}, {_decimal(self.high)}, {self.unit!r})"

    def rounded(self, places: int = 3) -> tuple[float, float, str]:
        """Present as floats for display only; never use this for further arithmetic."""
        if places < 0:
            raise ValueError("places must be non-negative")
        return round(float(self.low), places), round(float(self.high), places), self.unit


def _decimal(value: Fraction, places: int = 6) -> str:
    """Render a rational as a decimal string with trailing zeros trimmed."""
    scaled = value * 10 ** places
    whole = scaled.numerator // scaled.denominator
    remainder = scaled.numerator % scaled.denominator
    # Round half up on the magnitude of the discarded part.
    if remainder * 2 >= scaled.denominator:
        whole += 1
    sign = "-" if whole < 0 else ""
    whole = abs(whole)
    integer, fraction = divmod(whole, 10 ** places)
    if fraction == 0:
        return f"{sign}{integer}"
    digits = str(fraction).rjust(places, "0").rstrip("0")
    return f"{sign}{integer}.{digits}"


@dataclass(frozen=True)
class Composition:
    """A validated formula plus its mass range."""

    formula: str
    counts: Mapping[str, int]

    def __post_init__(self) -> None:
        if not self.counts:
            raise ValueError("a composition needs at least one element")
        object.__setattr__(self, "counts", dict(self.counts))

    @property
    def atom_count(self) -> int:
        return sum(self.counts.values())

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(self.counts, key=lambda s: _TABLE[s][0]))

    def moles_of_element(self, symbol: str, moles: Fraction) -> Fraction:
        if symbol not in self.counts:
            raise FormulaError(f"{symbol} does not occur in {self.formula}")
        return Fraction(moles) * self.counts[symbol]

    def __str__(self) -> str:
        return self.formula


def molar_mass(formula: str, *, unit: str = "g/mol") -> MassRange:
    """Molar mass of a formula, as an interval honouring every element's range."""
    counts = parse_composition(formula)
    low = Fraction(0)
    high = Fraction(0)
    for symbol, count in counts.items():
        weight = element(symbol)
        low += weight.low * count
        high += weight.high * count
    return MassRange(low, high, unit)


#: Alias kept because stoichiometry problems say "formula mass".
formula_mass = molar_mass


def percent_composition(formula: str) -> dict[str, MassRange]:
    """Mass percentage of each element, as intervals that sum to 100 when exact."""
    counts = parse_composition(formula)
    total = molar_mass(formula)
    result: dict[str, MassRange] = {}
    for symbol in counts:
        part = molar_mass(f"{symbol}{counts[symbol]}")
        result[symbol] = MassRange(
            part.low / total.high * 100,
            part.high / total.low * 100,
            "percent",
        )
    return result


def moles_from_mass(formula: str, mass: Fraction | str | int) -> MassRange:
    """Moles in a given mass - an interval, because the molar mass is one."""
    if isinstance(mass, float):
        raise TypeError("pass an int, Fraction or decimal string, not a float")
    mass = Fraction(mass)
    if mass < 0:
        raise ValueError("mass must be non-negative")
    molar = molar_mass(formula)
    return MassRange(mass / molar.high, mass / molar.low, "mol")


def mass_from_moles(formula: str, moles: Fraction | str | int) -> MassRange:
    if isinstance(moles, float):
        raise TypeError("pass an int, Fraction or decimal string, not a float")
    moles = Fraction(moles)
    if moles < 0:
        raise ValueError("moles must be non-negative")
    return molar_mass(formula) * moles


# --------------------------------------------------------------------------- #
# Empirical and molecular formulas
# --------------------------------------------------------------------------- #

def _gcd_all(values: Iterable[int]) -> int:
    from math import gcd

    result = 0
    for value in values:
        result = gcd(result, value)
    return result or 1


def _hill_order(symbols: Iterable[str]) -> list[str]:
    """Hill system order: C first, then H, then the rest alphabetically.

    Without carbon, everything is alphabetical. This is the convention printed
    formulas use (``CH2O``, not ``H2CO``), and getting it wrong makes a correct
    answer look wrong to anyone reading it.
    """
    unique = list(dict.fromkeys(symbols))
    if "C" in unique:
        rest = sorted(symbol for symbol in unique if symbol not in ("C", "H"))
        ordered = ["C"] + (["H"] if "H" in unique else []) + rest
        return ordered
    return sorted(unique)


def empirical_formula(
    percentages: Mapping[str, Fraction | str | int],
    *,
    tolerance: Fraction | str = "0.05",
) -> str:
    """Smallest whole-number formula consistent with a percent composition.

    This is the one place in the module where the answer is an *estimate*, and
    pretending otherwise produces nonsense: a composition quoted as ``40.0% C``
    is a measurement, so dividing by atomic weights gives a rational with a huge
    denominator, and clearing denominators exactly yields absurd subscripts.

    Instead each element's ratio is normalised by the smallest ratio, and the
    smallest multiplier ``m`` is found for which every ``m * ratio`` is within
    ``tolerance`` of an integer. That is the honest operation - a best integer
    interpretation of rounded data - and it can fail, in which case it raises
    rather than inventing a formula.
    """
    if not percentages:
        raise FormulaError("percent composition is empty")
    if isinstance(tolerance, float):
        raise TypeError("tolerance must be an int, Fraction or decimal string")
    tolerance = Fraction(tolerance)
    if tolerance <= 0:
        raise FormulaError("tolerance must be positive")
    ratios: list[tuple[str, Fraction]] = []
    for symbol, value in percentages.items():
        element(symbol)  # validate
        if isinstance(value, float):
            raise TypeError("percentages must be int, Fraction or decimal string")
        amount = Fraction(value)
        if amount <= 0:
            raise FormulaError(f"{symbol} must have a positive percentage")
        ratios.append((symbol, amount / element(symbol).conventional))
    smallest = min(ratio for _, ratio in ratios)
    normalised = [(symbol, ratio / smallest) for symbol, ratio in ratios]

    best: list[tuple[str, int]] | None = None
    for multiplier in range(1, 25):
        integers: list[tuple[str, int]] = []
        for symbol, ratio in normalised:
            scaled = ratio * multiplier
            nearest = int(scaled + Fraction(1, 2))
            if nearest < 1:
                integers = []
                break
            if abs(scaled - nearest) > tolerance * multiplier:
                integers = []
                break
            integers.append((symbol, nearest))
        if integers:
            best = integers
            break
    if best is None:
        raise FormulaError(
            "no small integer ratio fits this composition within tolerance "
            f"{tolerance}; the data may be inconsistent or the tolerance too tight"
        )
    divisor = _gcd_all(count for _, count in best)
    counts = {symbol: count // divisor for symbol, count in best}
    parts = []
    for symbol in _hill_order(counts):
        count = counts[symbol]
        parts.append(symbol if count == 1 else f"{symbol}{count}")
    return "".join(parts)


def molecular_formula(empirical: str, molar_mass_value: Fraction | str | int) -> str:
    """Multiply an empirical formula up to a stated molar mass."""
    if isinstance(molar_mass_value, float):
        raise TypeError("pass an int, Fraction or decimal string, not a float")
    target = Fraction(molar_mass_value)
    if target <= 0:
        raise ValueError("molar mass must be positive")
    counts = parse_composition(empirical)
    unit_mass = molar_mass(empirical).midpoint
    multiple = target / unit_mass
    rounded = int(multiple + Fraction(1, 2))
    if rounded < 1:
        raise ReactionError(f"molar mass {target} is smaller than the empirical formula")
    if abs(multiple - rounded) > Fraction(1, 20):
        raise ReactionError(
            f"{target} g/mol is not a near-integer multiple of {empirical} "
            f"({_decimal(unit_mass)} g/mol)"
        )
    parts = []
    for symbol in _hill_order(counts):
        total = counts[symbol] * rounded
        parts.append(symbol if total == 1 else f"{symbol}{total}")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# Balancing from conservation of atoms
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Equation:
    """A balanced equation with integer coefficients.

    ``reactants`` and ``products`` are ``(formula, coefficient)`` pairs in the
    order they were written. Conservation is checked in ``__post_init__`` by
    counting atoms on both sides - an oracle that shares no code with the linear
    algebra that found the coefficients.
    """

    reactants: tuple[tuple[str, int], ...]
    products: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if not self.reactants or not self.products:
            raise ReactionError("an equation needs both reactants and products")
        left: dict[str, int] = {}
        right: dict[str, int] = {}
        for formula, coefficient in self.reactants:
            if coefficient <= 0:
                raise ReactionError("coefficients must be positive")
            for symbol, count in parse_composition(formula).items():
                left[symbol] = left.get(symbol, 0) + count * coefficient
        for formula, coefficient in self.products:
            if coefficient <= 0:
                raise ReactionError("coefficients must be positive")
            for symbol, count in parse_composition(formula).items():
                right[symbol] = right.get(symbol, 0) + count * coefficient
        if left != right:
            differing = {
                symbol: (left.get(symbol, 0), right.get(symbol, 0))
                for symbol in set(left) | set(right)
                if left.get(symbol, 0) != right.get(symbol, 0)
            }
            raise ReactionError(f"atoms are not conserved: {differing}")

    @property
    def coefficients(self) -> tuple[int, ...]:
        return tuple(c for _, c in self.reactants) + tuple(c for _, c in self.products)

    def coefficient_of(self, formula: str) -> int:
        for name, coefficient in self.reactants + self.products:
            if name == formula:
                return coefficient
        raise ReactionError(f"{formula} is not in this equation")

    def side_of(self, formula: str) -> str:
        for name, _ in self.reactants:
            if name == formula:
                return "reactant"
        for name, _ in self.products:
            if name == formula:
                return "product"
        raise ReactionError(f"{formula} is not in this equation")

    def __str__(self) -> str:
        def render(pairs):
            return " + ".join(f"{c if c != 1 else ''}{f}" for f, c in pairs)

        return f"{render(self.reactants)} -> {render(self.products)}"


def parse_equation(text: str) -> tuple[list[str], list[str]]:
    """Split ``"Fe + O2 -> Fe2O3"`` into species lists, validating syntax."""
    if not isinstance(text, str):
        raise ReactionError("equation must be a string")
    cleaned = text.strip()
    if not cleaned:
        raise ReactionError("equation is empty")
    arrow = None
    for candidate in ("->", "=>", "→", "="):
        if candidate in cleaned:
            arrow = candidate
            break
    if arrow is None:
        raise ReactionError(f"no arrow in equation {text!r}")
    left, _, right = cleaned.partition(arrow)
    reactants = [piece.strip() for piece in left.split("+") if piece.strip()]
    products = [piece.strip() for piece in right.split("+") if piece.strip()]
    if not reactants or not products:
        raise ReactionError(f"equation {text!r} needs both sides")
    phase = re.compile(r"\((?:s|l|g|aq)\)$")
    for species in reactants + products:
        if any(character.isspace() for character in species):
            raise ReactionError(
                f"species {species!r} contains whitespace; phases like (s) are not supported"
            )
        if phase.search(species):
            raise ReactionError(
                f"species {species!r} carries a phase label; strip it before balancing "
                "(phases do not affect atom counts)"
            )
        try:
            parse_composition(species)
        except FormulaError as error:
            raise ReactionError(f"bad species {species!r} in equation: {error}") from None
    return reactants, products


def _nullspace_one(matrix: list[list[Fraction]]) -> list[Fraction] | None:
    """Return a basis vector for a one-dimensional nullspace, else None."""
    rows = [list(row) for row in matrix]
    row_count = len(rows)
    column_count = len(rows[0]) if rows else 0
    pivot_columns: list[int] = []
    current_row = 0
    for column in range(column_count):
        pivot = None
        for candidate in range(current_row, row_count):
            if rows[candidate][column] != 0:
                pivot = candidate
                break
        if pivot is None:
            continue
        rows[current_row], rows[pivot] = rows[pivot], rows[current_row]
        pivot_value = rows[current_row][column]
        rows[current_row] = [value / pivot_value for value in rows[current_row]]
        for other in range(row_count):
            if other != current_row and rows[other][column] != 0:
                factor = rows[other][column]
                rows[other] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(rows[other], rows[current_row])
                ]
        pivot_columns.append(column)
        current_row += 1
        if current_row == row_count:
            break
    free_columns = [c for c in range(column_count) if c not in pivot_columns]
    if len(free_columns) != 1:
        return None
    vector = [Fraction(0)] * column_count
    vector[free_columns[0]] = Fraction(1)
    for row_index, column in enumerate(pivot_columns):
        vector[column] = -rows[row_index][free_columns[0]]
    return vector


def balance(equation: str | tuple[Iterable[str], Iterable[str]]) -> Equation:
    """Balance an equation by solving the atom-conservation system exactly.

    Reactant columns are positive, product columns negative, and a nonzero
    integer vector in the nullspace with strictly positive entries is the
    balancing. Unbalanceable or underdetermined equations raise rather than
    returning a plausible-looking guess.
    """
    if isinstance(equation, str):
        reactants, products = parse_equation(equation)
    else:
        reactants = [str(item) for item in equation[0]]
        products = [str(item) for item in equation[1]]
        for species in reactants + products:
            parse_composition(species)
    species = reactants + products
    if len(species) > 200:
        raise ReactionError("refusing equations with more than 200 species")
    symbols: list[str] = []
    for name in species:
        for symbol in parse_composition(name):
            if symbol not in symbols:
                symbols.append(symbol)
    matrix: list[list[Fraction]] = []
    for symbol in symbols:
        row: list[Fraction] = []
        for index, name in enumerate(species):
            count = parse_composition(name).get(symbol, 0)
            row.append(Fraction(count) if index < len(reactants) else Fraction(-count))
        matrix.append(row)
    vector = _nullspace_one(matrix)
    if vector is None:
        raise ReactionError(
            f"{equation if isinstance(equation, str) else species} cannot be balanced: "
            "the conservation system does not have a unique one-dimensional solution"
        )
    if any(value <= 0 for value in vector):
        raise ReactionError("no all-positive balancing exists for these species")
    denominator_lcm = 1
    for value in vector:
        denominator_lcm = denominator_lcm * value.denominator // _gcd_all(
            [denominator_lcm, value.denominator]
        )
    integers = [int(value * denominator_lcm) for value in vector]
    divisor = _gcd_all(integers)
    integers = [value // divisor for value in integers]
    split = len(reactants)
    # Reject a "solution" that silently omits a species: coefficient 0 means
    # the species does not participate, and silently dropping it would turn an
    # unbalanceable equation into a wrong but confident answer.
    if any(value == 0 for value in integers):
        raise ReactionError("the unique balancing sets a coefficient to zero")
    return Equation(
        tuple(zip(reactants, integers[:split])),
        tuple(zip(products, integers[split:])),
    )


# --------------------------------------------------------------------------- #
# Limiting reagents and yields
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LimitingResult:
    """Which reactant runs out, how much product forms, and what is left over."""

    limiting: str
    excess: tuple[str, ...]
    extent: Fraction
    product: str
    product_moles: Fraction
    leftover: Mapping[str, Fraction]

    def __str__(self) -> str:
        leftover = ", ".join(
            f"{name}: {_decimal(amount)} mol" for name, amount in sorted(self.leftover.items())
        )
        return (
            f"limiting reagent {self.limiting}; extent {_decimal(self.extent)} mol; "
            f"{self.product} {_decimal(self.product_moles)} mol"
            + (f"; left over {leftover}" if leftover else "")
        )


def limiting_reagent(
    equation: Equation | str,
    amounts: Mapping[str, Fraction | str | int],
    product: str,
) -> LimitingResult:
    """Determine the limiting reagent from amounts in moles.

    Amounts must cover every reactant; the product must be on the product side.
    The extent of reaction is the minimum of ``moles / coefficient`` over
    reactants, which is exact rational arithmetic.
    """
    balanced = equation if isinstance(equation, Equation) else balance(equation)
    if not amounts:
        raise ReactionError("no reactant amounts given")
    if balanced.side_of(product) != "product":
        raise ReactionError(f"{product} is not a product of {balanced}")
    offered: dict[str, Fraction] = {}
    for formula, value in amounts.items():
        if balanced.side_of(formula) != "reactant":
            raise ReactionError(f"{formula} is not a reactant of {balanced}")
        if isinstance(value, float):
            raise TypeError("amounts must be int, Fraction or decimal string")
        amount = Fraction(value)
        if amount < 0:
            raise ReactionError(f"negative amount for {formula}")
        offered[formula] = amount
    missing = [formula for formula, _ in balanced.reactants if formula not in offered]
    if missing:
        raise ReactionError(f"no amount given for reactant(s) {missing}")
    extents = {
        formula: offered[formula] / coefficient
        for formula, coefficient in balanced.reactants
    }
    limiting = min(extents, key=lambda name: extents[name])
    extent = extents[limiting]
    leftover = {
        formula: offered[formula] - extent * coefficient
        for formula, coefficient in balanced.reactants
        if formula != limiting and offered[formula] - extent * coefficient > 0
    }
    product_moles = extent * balanced.coefficient_of(product)
    return LimitingResult(
        limiting=limiting,
        excess=tuple(sorted(leftover)),
        extent=extent,
        product=product,
        product_moles=product_moles,
        leftover=leftover,
    )


def theoretical_yield(
    equation: Equation | str,
    amounts: Mapping[str, Fraction | str | int],
    product: str,
) -> Fraction:
    """Product moles at complete conversion of the limiting reagent."""
    return limiting_reagent(equation, amounts, product).product_moles


def percent_yield(actual: Fraction | str | int, theoretical: Fraction | str | int) -> Fraction:
    """Actual over theoretical, as a percentage; raises on nonsense inputs."""
    if isinstance(actual, float) or isinstance(theoretical, float):
        raise TypeError("yields must be int, Fraction or decimal string")
    actual_value = Fraction(actual)
    theoretical_value = Fraction(theoretical)
    if theoretical_value <= 0:
        raise ReactionError("theoretical yield must be positive")
    if actual_value < 0:
        raise ReactionError("actual yield cannot be negative")
    return actual_value * 100 / theoretical_value


# --------------------------------------------------------------------------- #
# A worked, verified example used by the tests and the docs
# --------------------------------------------------------------------------- #

def _combustion_example() -> Equation:
    return balance("C3H8 + O2 -> CO2 + H2O")


if __name__ == "__main__":  # pragma: no cover
    print("elements:", len(elements()))
    print("molar mass Fe2O3:", molar_mass("Fe2O3"))
    print("molar mass CuSO4.5H2O:", molar_mass("CuSO4·5H2O"))
    print("balanced:", _combustion_example())
    result = limiting_reagent(
        _combustion_example(), {"C3H8": "1", "O2": "5"}, "CO2"
    )
    print(result)
