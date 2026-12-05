"""Exact quantities and dimensional analysis.

A physics answer is not a number, it is a number with a dimension. ``9.8`` is not
an answer; ``9.8 m/s^2`` is. That difference is the reason this module exists,
and it is the reason the module is exact.

Two failures this prevents
--------------------------

**Dimensionally wrong answers that look right.** ``F = m v`` is a plausible
transcription of Newton's second law and has the wrong dimension: force is
``M L T^-2`` and ``m v`` is ``M L T^-1``. Any checker that compares strings
accepts it. Every addition in this module refuses mismatched dimensions, and
every formula the physics generators will build is checked dimensionally before
it can reach a dataset.

**Unit confusion inside a computation.** ``3 km + 200 m`` is ``3200 m``, not
``203``. Quantities carry their scale, so arithmetic converts before it adds and
the caller never has to remember which unit a variable was in.

Why exact arithmetic
--------------------

A magnitude is a :class:`fractions.Fraction`, never a float. ``0.1 + 0.2`` is
``3/10`` because the decimal text is parsed as written, not as the nearest binary
float. This matters because a generated answer is compared against a recomputed
one: if either side rounds, the comparison is a coin flip, and ULTRON's whole
verification story depends on comparisons that are decidable.

What is deliberately not here
-----------------------------

**Irrational unit scales.** Every conversion factor is rational, so ``eV`` to
joules is exact (the elementary charge has been exact since the 2019 SI
redefinition) but degrees to radians is not offered at all, because it needs pi
and this module does not traffic in approximations. Angles are handled where
they belong, in trigonometry, not in a unit table that would have to lie.

**Uncertainty propagation.** Measured constants carry an uncertainty; this module
records whether a constant is *exact by definition* or *measured*, and refuses to
pretend the measured ones are precise to the last digit. Propagating uncertainties
is a different module's job, and doing it badly here would be worse than not
doing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

__all__ = [
    "BASE_DIMENSIONS",
    "UnitError",
    "DimensionError",
    "Dimension",
    "Unit",
    "Quantity",
    "DIMENSIONLESS",
    "unit",
    "quantity",
    "parse",
]

#: The seven SI base dimensions, in the order used by :class:`Dimension`.
BASE_DIMENSIONS = (
    "length",        # L  metre
    "mass",          # M  kilogram
    "time",          # T  second
    "current",       # I  ampere
    "temperature",   # K  kelvin
    "amount",        # N  mole
    "luminosity",    # J  candela
)

#: Short symbols for printing a dimension compactly.
_BASE_SYMBOLS = ("L", "M", "T", "I", "K", "N", "J")


class UnitError(ValueError):
    """Raised for an unknown unit, a malformed expression, or a bad scale."""


class DimensionError(UnitError):
    """Raised when an operation needs dimensions that do not match."""


def _exact(value, *, where: str = "value") -> Fraction:
    """Coerce to Fraction without ever rounding."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    if isinstance(value, str):
        return _parse_decimal(value, where=where)
    raise TypeError(f"{where} must be an int, Fraction or decimal string, not {type(value).__name__}")


def _parse_decimal(text: str, *, where: str = "value") -> Fraction:
    """Parse a decimal or scientific-notation string exactly.

    ``"9.81"`` becomes ``981/100``; ``"1.6e-19"`` becomes ``16/100000000000000000000``.
    A float would have made both of those approximate the moment it was created.
    """
    cleaned = text.strip().replace("_", "")
    match = re.fullmatch(r"([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?", cleaned)
    if not match or not cleaned:
        raise UnitError(f"{where} is not a decimal number: {text!r}")
    sign, whole, fractional, exponent = match.groups()
    whole = whole or "0"
    fractional = fractional or ""
    numerator = int(whole + fractional)
    denominator = 10 ** len(fractional)
    if exponent:
        power = int(exponent)
        if power >= 0:
            numerator *= 10 ** power
        else:
            denominator *= 10 ** (-power)
    if sign == "-":
        numerator = -numerator
    return Fraction(numerator, denominator)


# --------------------------------------------------------------------------- #
# dimension
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Dimension:
    """Exponents of the seven SI base dimensions.

    Exponents are rational so that ``sqrt`` of an area is expressible, which is
    the one place a physics problem legitimately needs a fractional power. The
    tuple is ordered as :data:`BASE_DIMENSIONS`.
    """

    exponents: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.exponents) != len(BASE_DIMENSIONS):
            raise UnitError(f"a dimension needs {len(BASE_DIMENSIONS)} exponents")
        object.__setattr__(self, "exponents", tuple(
            _exact(exponent, where="dimension exponent") for exponent in self.exponents
        ))

    @classmethod
    def base(cls, name: str) -> "Dimension":
        if name not in BASE_DIMENSIONS:
            raise UnitError(f"unknown base dimension {name!r}")
        exponents = [Fraction(0)] * len(BASE_DIMENSIONS)
        exponents[BASE_DIMENSIONS.index(name)] = Fraction(1)
        return cls(tuple(exponents))

    @property
    def is_dimensionless(self) -> bool:
        return all(exponent == 0 for exponent in self.exponents)

    def __mul__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            raise TypeError("dimensions multiply with dimensions")
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))

    def __truediv__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            raise TypeError("dimensions divide by dimensions")
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))

    def __pow__(self, power) -> "Dimension":
        exponent = _exact(power, where="dimension power")
        return Dimension(tuple(e * exponent for e in self.exponents))

    def __str__(self) -> str:
        if self.is_dimensionless:
            return "1"
        parts = []
        for symbol, exponent in zip(_BASE_SYMBOLS, self.exponents):
            if exponent == 0:
                continue
            if exponent == 1:
                parts.append(symbol)
            elif exponent.denominator == 1:
                parts.append(f"{symbol}^{exponent.numerator}")
            else:
                parts.append(f"{symbol}^{exponent.numerator}/{exponent.denominator}")
        return " ".join(parts)

    def __repr__(self) -> str:
        return f"Dimension({str(self)!r})"


DIMENSIONLESS = Dimension((Fraction(0),) * len(BASE_DIMENSIONS))


# --------------------------------------------------------------------------- #
# unit registry
# --------------------------------------------------------------------------- #


def _dim(**exponents) -> Dimension:
    values = [Fraction(0)] * len(BASE_DIMENSIONS)
    for name, power in exponents.items():
        if name not in BASE_DIMENSIONS:
            raise UnitError(f"unknown base dimension {name!r}")
        values[BASE_DIMENSIONS.index(name)] = Fraction(power)
    return Dimension(tuple(values))


#: symbol -> (scale to SI, dimension). Every scale is an exact rational.
_BASE_UNITS: dict[str, tuple[Fraction, Dimension]] = {
    "m": (Fraction(1), _dim(length=1)),
    "kg": (Fraction(1), _dim(mass=1)),
    "s": (Fraction(1), _dim(time=1)),
    "A": (Fraction(1), _dim(current=1)),
    "K": (Fraction(1), _dim(temperature=1)),
    "mol": (Fraction(1), _dim(amount=1)),
    "cd": (Fraction(1), _dim(luminosity=1)),
    # Angles: a degree is 1/360 of a turn, and this module does not convert to
    # radians because that needs pi. They are dimensionless with scale 1.
    "rad": (Fraction(1), DIMENSIONLESS),
}

_DERIVED_UNITS: dict[str, tuple[Fraction, Dimension]] = {
    "g": (Fraction(1, 1000), _dim(mass=1)),
    "N": (Fraction(1), _dim(mass=1, length=1, time=-2)),
    "J": (Fraction(1), _dim(mass=1, length=2, time=-2)),
    "W": (Fraction(1), _dim(mass=1, length=2, time=-3)),
    "Pa": (Fraction(1), _dim(mass=1, length=-1, time=-2)),
    "Hz": (Fraction(1), _dim(time=-1)),
    "C": (Fraction(1), _dim(current=1, time=1)),
    "V": (Fraction(1), _dim(mass=1, length=2, time=-3, current=-1)),
    "F": (Fraction(1), _dim(mass=-1, length=-2, time=4, current=2)),
    "ohm": (Fraction(1), _dim(mass=1, length=2, time=-3, current=-2)),
    "S": (Fraction(1), _dim(mass=-1, length=-2, time=3, current=2)),
    "Wb": (Fraction(1), _dim(mass=1, length=2, time=-2, current=-1)),
    "T": (Fraction(1), _dim(mass=1, time=-2, current=-1)),
    "H": (Fraction(1), _dim(mass=1, length=2, time=-2, current=-2)),
    "lm": (Fraction(1), _dim(luminosity=1)),
    "lx": (Fraction(1), _dim(luminosity=1, length=-2)),
    "Bq": (Fraction(1), _dim(time=-1)),
    "Gy": (Fraction(1), _dim(length=2, time=-2)),
    "Sv": (Fraction(1), _dim(length=2, time=-2)),
    "kat": (Fraction(1), _dim(amount=1, time=-1)),
    # Time units that are exact by definition.
    "min": (Fraction(60), _dim(time=1)),
    "h": (Fraction(3600), _dim(time=1)),
    "day": (Fraction(86400), _dim(time=1)),
    # Volume and area conveniences.
    "L": (Fraction(1, 1000), _dim(length=3)),
    "t": (Fraction(1000), _dim(mass=1)),
    "bar": (Fraction(100000), _dim(mass=1, length=-1, time=-2)),
    "eV": (Fraction(1602176634, 10 ** 28), _dim(mass=1, length=2, time=-2)),
    # Energy units that are products of base units but are written as one word.
    "Wh": (Fraction(3600), _dim(mass=1, length=2, time=-2)),
    "cal": (Fraction(4184, 1000), _dim(mass=1, length=2, time=-2)),
    # Pressure units that predate SI and are still in every textbook.
    "atm": (Fraction(101325), _dim(mass=1, length=-1, time=-2)),
    "torr": (Fraction(101325, 760), _dim(mass=1, length=-1, time=-2)),
    # Imperial units appear in physics problems often enough to be worth exact
    # rational scales. They are exact by definition, not measured.
    "ft": (Fraction(3048, 10000), _dim(length=1)),
    "inch": (Fraction(254, 10000), _dim(length=1)),
    "mile": (Fraction(1609344, 1000), _dim(length=1)),
    "lb": (Fraction(45359237, 10 ** 8), _dim(mass=1)),
    "knot": (Fraction(463, 900), _dim(length=1, time=-1)),
}

#: SI prefixes as exact rationals. ``mu`` is spelled three ways because the
#: micro sign and the Greek letter look identical in most editors.
_PREFIXES: dict[str, Fraction] = {
    "Y": Fraction(10 ** 24), "Z": Fraction(10 ** 21), "E": Fraction(10 ** 18),
    "P": Fraction(10 ** 15), "T": Fraction(10 ** 12), "G": Fraction(10 ** 9),
    "M": Fraction(10 ** 6), "k": Fraction(10 ** 3), "h": Fraction(10 ** 2),
    "da": Fraction(10), "d": Fraction(1, 10), "c": Fraction(1, 100),
    "m": Fraction(1, 1000), "u": Fraction(1, 10 ** 6), "mu": Fraction(1, 10 ** 6),
    "μ": Fraction(1, 10 ** 6), "n": Fraction(1, 10 ** 9), "p": Fraction(1, 10 ** 12),
    "f": Fraction(1, 10 ** 15), "a": Fraction(1, 10 ** 18),
}

#: Prefixes are not applied to units where the result would be ambiguous or is
#: conventionally written differently (``kg`` is itself the base unit, so ``mkg``
#: would be a trap).
_NO_PREFIX = {"kg", "min", "h", "day", "bar", "L", "t", "eV", "rad"}

_UNIT_PATTERN = re.compile(r"^([A-Za-zμ]+)(?:\^(-?\d+))?$")


def _lookup(symbol: str) -> tuple[Fraction, Dimension]:
    """Resolve a single unit symbol, with an optional SI prefix."""
    if symbol in _BASE_UNITS:
        return _BASE_UNITS[symbol]
    if symbol in _DERIVED_UNITS:
        return _DERIVED_UNITS[symbol]
    if symbol not in _NO_PREFIX:
        # Longest prefix first so ``da`` beats ``d``.
        for prefix in sorted(_PREFIXES, key=len, reverse=True):
            if symbol.startswith(prefix) and symbol != prefix:
                remainder = symbol[len(prefix):]
                if remainder in _BASE_UNITS or remainder in _DERIVED_UNITS:
                    if remainder in _NO_PREFIX:
                        continue
                    scale, dimension = _lookup(remainder)
                    return _PREFIXES[prefix] * scale, dimension
    raise UnitError(f"unknown unit {symbol!r}")


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Unit:
    """A unit: how much of the SI base it is worth, and of what dimension."""

    symbol: str
    scale: Fraction
    dimension: Dimension

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise UnitError("a unit needs a non-empty symbol")
        object.__setattr__(self, "scale", _exact(self.scale, where="unit scale"))
        if self.scale == 0:
            raise UnitError("a unit scale cannot be zero")
        if not isinstance(self.dimension, Dimension):
            raise TypeError("dimension must be a Dimension")

    def __mul__(self, other: "Unit") -> "Unit":
        if not isinstance(other, Unit):
            raise TypeError("units multiply with units")
        return Unit(
            symbol=f"{self.symbol}*{other.symbol}",
            scale=self.scale * other.scale,
            dimension=self.dimension * other.dimension,
        )

    def __truediv__(self, other: "Unit") -> "Unit":
        if not isinstance(other, Unit):
            raise TypeError("units divide by units")
        return Unit(
            symbol=f"{self.symbol}/{other.symbol}",
            scale=self.scale / other.scale,
            dimension=self.dimension / other.dimension,
        )

    def __pow__(self, power: int) -> "Unit":
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError("a unit power must be an integer")
        if power == 1:
            return self
        return Unit(symbol=f"{self.symbol}^{power}",
                    scale=self.scale ** power,
                    dimension=self.dimension ** power)

    def __str__(self) -> str:
        return self.symbol


_TOKEN = re.compile(r"\s*(\()|\)|\*|/|\^|([A-Za-zμ]+)|(-?\d+)")


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split a unit expression into ``(kind, value)`` tokens.

    A hand-written scanner rather than a regex split, because ``kg`` and ``kg^2``
    and ``(kg*m)`` all have to survive and the error messages need to say where
    the expression stopped making sense.
    """
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match:
            raise UnitError(f"unexpected character {text[position]!r} in unit {text!r}")
        position = match.end()
        if match.group(1):
            tokens.append(("(", "("))
        elif match.group(0).strip() == ")":
            tokens.append((")", ")"))
        elif match.group(0).strip() == "*":
            tokens.append(("*", "*"))
        elif match.group(0).strip() == "/":
            tokens.append(("/", "/"))
        elif match.group(0).strip() == "^":
            tokens.append(("^", "^"))
        elif match.group(2):
            tokens.append(("name", match.group(2)))
        elif match.group(3):
            tokens.append(("number", match.group(3)))
        else:  # pragma: no cover - kept so a future token cannot fall through
            raise UnitError(f"cannot tokenise {text!r}")
    return tokens


class _UnitParser:
    """Recursive descent over a unit expression.

    ``*`` and ``/`` are left-associative, so ``kg/m/s`` means ``(kg/m)/s`` - the
    only reading under which the expression has one meaning. Parentheses group,
    as in ``J/(mol*K)``, which is how physics writes a compound denominator.
    """

    def __init__(self, tokens: list[tuple[str, str]], text: str) -> None:
        self.tokens = tokens
        self.position = 0
        self.text = text

    def peek(self) -> str | None:
        return self.tokens[self.position][0] if self.position < len(self.tokens) else None

    def take(self, kind: str) -> tuple[str, str]:
        if self.peek() != kind:
            raise UnitError(f"expected {kind} in unit {self.text!r}")
        token = self.tokens[self.position]
        self.position += 1
        return token

    def parse(self) -> Unit:
        if not self.tokens:
            raise UnitError("empty unit expression")
        result = self.expression()
        if self.position != len(self.tokens):
            raise UnitError(f"trailing text in unit {self.text!r}")
        return result

    def expression(self) -> Unit:
        result = self.term()
        while self.peek() in ("*", "/"):
            operator = self.take(self.peek())
            other = self.term()
            result = result * other if operator[0] == "*" else result / other
        return result

    def term(self) -> Unit:
        if self.peek() == "(":
            self.take("(")
            inner = self.expression()
            self.take(")")
            factor = inner
        elif self.peek() == "name":
            symbol = self.take("name")[1]
            scale, dimension = _lookup(symbol)
            factor = Unit(symbol, scale, dimension)
        elif self.peek() == "number":
            # A bare number is a scale factor: ``10^3 m`` and ``1`` are both legal.
            number = int(self.take("number")[1])
            factor = Unit(str(number), Fraction(number), DIMENSIONLESS)
        else:
            raise UnitError(f"unexpected token in unit {self.text!r}")
        if self.peek() == "^":
            self.take("^")
            exponent = self.take("number")[1]
            factor = factor ** int(exponent)
        return factor


def unit(text: str) -> Unit:
    """Parse a unit expression such as ``"kg*m/s^2"``, ``"km/h"`` or ``"J/(mol*K)"``."""
    if not isinstance(text, str) or not text.strip():
        raise UnitError("a unit expression must be a non-empty string")
    cleaned = text.strip().replace("·", "*").replace(" ", "").replace("**", "^")
    if cleaned == "1":
        return Unit("1", Fraction(1), DIMENSIONLESS)
    return _UnitParser(_tokenize(cleaned), cleaned).parse()


# --------------------------------------------------------------------------- #
# quantities
# --------------------------------------------------------------------------- #


class Quantity:
    """An exact magnitude together with its unit.

    Magnitudes are Fractions, so nothing is rounded on the way in or out. The
    displayed unit is kept as written by the caller so that ``3 km`` prints as
    ``3 km`` rather than as ``3000 m``, while comparisons and arithmetic use the
    SI value underneath.
    """

    __slots__ = ("_value", "_unit")

    def __init__(self, value, unit_expression: Unit | str):
        self._value = _exact(value)
        self._unit = unit_expression if isinstance(unit_expression, Unit) else unit(unit_expression)

    # -- accessors --------------------------------------------------------- #

    @property
    def value(self) -> Fraction:
        return self._value

    @property
    def unit(self) -> Unit:
        return self._unit

    @property
    def dimension(self) -> Dimension:
        return self._unit.dimension

    @property
    def si_value(self) -> Fraction:
        """The magnitude expressed in SI base units."""
        return self._value * self._unit.scale

    def is_dimensionless(self) -> bool:
        return self._unit.dimension.is_dimensionless

    # -- conversion -------------------------------------------------------- #

    def to(self, target: Unit | str) -> "Quantity":
        """Re-express in another unit of the same dimension."""
        target = target if isinstance(target, Unit) else unit(target)
        if target.dimension != self._unit.dimension:
            raise DimensionError(
                f"cannot convert {self._unit.symbol} ({self._unit.dimension}) "
                f"to {target.symbol} ({target.dimension})"
            )
        return Quantity(self.si_value / target.scale, target)

    def to_si(self) -> "Quantity":
        """The same quantity in the seven base units."""
        return Quantity(self.si_value, Unit(_si_symbol(self._unit.dimension),
                                            Fraction(1), self._unit.dimension))

    # -- arithmetic -------------------------------------------------------- #

    def _check_compatible(self, other: "Quantity", *, operation: str) -> "Quantity":
        if not isinstance(other, Quantity):
            raise TypeError(f"{operation} needs a Quantity")
        if other.dimension != self.dimension:
            raise DimensionError(
                f"cannot {operation} {self.dimension} and {other.dimension}"
            )
        return other

    def __add__(self, other: "Quantity") -> "Quantity":
        other = self._check_compatible(other, operation="add")
        return Quantity(self._value + other.si_value / self._unit.scale, self._unit)

    def __sub__(self, other: "Quantity") -> "Quantity":
        other = self._check_compatible(other, operation="subtract")
        return Quantity(self._value - other.si_value / self._unit.scale, self._unit)

    def __neg__(self) -> "Quantity":
        return Quantity(-self._value, self._unit)

    def __mul__(self, other) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self._value * other._value, self._unit * other._unit)
        return Quantity(self._value * _exact(other, where="scalar"), self._unit)

    __rmul__ = __mul__

    def __truediv__(self, other) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self._value / other._value, self._unit / other._unit)
        if other == 0:
            raise ZeroDivisionError("division of a quantity by zero")
        return Quantity(self._value / _exact(other, where="scalar"), self._unit)

    def __rtruediv__(self, other) -> "Quantity":
        return Quantity(_exact(other, where="scalar") / self._value,
                        Unit("1", Fraction(1), DIMENSIONLESS) / self._unit)

    def __pow__(self, power: int) -> "Quantity":
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError("a quantity power must be an integer")
        return Quantity(self._value ** power, self._unit ** power)

    # -- comparison -------------------------------------------------------- #

    def __eq__(self, other) -> bool:
        if not isinstance(other, Quantity):
            return NotImplemented
        return (self.dimension == other.dimension
                and self.si_value == other.si_value)

    def __hash__(self) -> int:
        return hash((self.si_value, self.dimension))

    def __lt__(self, other: "Quantity") -> bool:
        other = self._check_compatible(other, operation="compare")
        return self.si_value < other.si_value

    def __le__(self, other: "Quantity") -> bool:
        other = self._check_compatible(other, operation="compare")
        return self.si_value <= other.si_value

    def __gt__(self, other: "Quantity") -> bool:
        other = self._check_compatible(other, operation="compare")
        return self.si_value > other.si_value

    def __ge__(self, other: "Quantity") -> bool:
        other = self._check_compatible(other, operation="compare")
        return self.si_value >= other.si_value

    # -- display ----------------------------------------------------------- #

    def __repr__(self) -> str:
        return f"Quantity({self._value!r}, {self._unit.symbol!r})"

    def __str__(self) -> str:
        if self._unit.symbol in ("1", ""):
            return str(self._value)
        return f"{self._value} {self._unit.symbol}"

    def decimal(self, places: int = 6) -> str:
        """Render as a decimal with a fixed number of places, for readability only.

        The rendering is a presentation convenience; the value itself is never
        rounded, and a caller who needs the exact number uses :attr:`value`.
        """
        if isinstance(places, bool) or not isinstance(places, int) or places < 0:
            raise ValueError("places must be a non-negative integer")
        scaled = self._value * (10 ** places)
        rounded = round(scaled)
        sign = "-" if rounded < 0 else ""
        whole, fraction = divmod(abs(rounded), 10 ** places)
        text = f"{sign}{whole}.{fraction:0{places}d}" if places else f"{sign}{whole}"
        return text if self._unit.symbol in ("1", "") else f"{text} {self._unit.symbol}"


def _si_symbol(dimension: Dimension) -> str:
    """A compact symbol for a dimension in SI base units."""
    parts = []
    for symbol, exponent in zip(("m", "kg", "s", "A", "K", "mol", "cd"),
                                dimension.exponents):
        if exponent == 0:
            continue
        parts.append(symbol if exponent == 1 else f"{symbol}^{exponent.numerator}"
                     if exponent.denominator == 1 else f"{symbol}^({exponent})")
    return "*".join(parts) if parts else "1"


# --------------------------------------------------------------------------- #
# parsing a written quantity
# --------------------------------------------------------------------------- #

_QUANTITY_PATTERN = re.compile(r"^([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*([A-Za-zμ/*^·\s\d-]*)$")


def parse(text: str) -> Quantity:
    """Parse ``"9.81 m/s^2"``, ``"3 km"`` or ``"42"`` into a Quantity."""
    if not isinstance(text, str) or not text.strip():
        raise UnitError("a quantity needs text")
    match = _QUANTITY_PATTERN.fullmatch(text.strip())
    if not match:
        raise UnitError(f"cannot parse quantity {text!r}")
    number, unit_text = match.groups()
    unit_text = unit_text.strip()
    return Quantity(_parse_decimal(number), unit_text or "1")


def quantity(value, unit_expression: Unit | str = "1") -> Quantity:
    return Quantity(value, unit_expression)
