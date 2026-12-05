"""Physical constants, with exactness recorded rather than assumed.

Since the 2019 redefinition of the SI, seven constants are **exact by
definition**: the speed of light, Planck's constant, the elementary charge, the
Boltzmann constant, the Avogadro constant, the caesium hyperfine frequency, and
the luminous efficacy. Everything else is *measured*, with an uncertainty that a
generated problem must not pretend away.

That distinction is the whole point of this module. ``c = 299792458 m/s`` is not
an approximation of anything - it is the definition. ``G = 6.67430e-11`` is a
measurement with a relative uncertainty of about 2.2e-5, and a problem that uses
it to six significant figures is claiming precision the constant does not have.

Why it belongs here
-------------------

ULTRON's rule is that an answer is either exact or refused. Constants are where
that rule is easiest to break by accident: write ``g = 9.81`` and a student's
answer of ``9.80665`` marks wrong, while writing ``g = 9.80665`` and treating it
as measured is a smaller lie but still a lie. Each constant here therefore
carries:

* its :class:`~ultron_core.units.Quantity` value, exact as a rational;
* whether it is exact by definition;
* for measured constants, the relative uncertainty as a rational, so a checker
  can decide whether two answers agree *within* the stated precision.

The values are the CODATA 2018 adjustments, which are the ones the 2019 SI makes
canonical.

Absent on purpose: hbar, the Stefan-Boltzmann constant, and the permittivity of
free space's closed forms all carry a factor of pi. Their values are irrational,
so any finite decimal for them is an approximation, and this module does not
store approximations in a table that claims to hold exact numbers. A caller who
needs them multiplies the exact constants by pi at the point of use, where the
approximation is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .units import unit

__all__ = [
    "Constant",
    "UnknownConstant",
    "CONSTANTS",
    "EXACT_CONSTANTS",
    "MEASURED_CONSTANTS",
    "lookup",
    "constants_matching",
    "describe",
]


class UnknownConstant(KeyError):
    """Raised when a constant name or symbol is not in the table."""


@dataclass(frozen=True)
class Constant:
    """A named physical constant with its value, unit, and status."""

    name: str
    symbol: str
    value: Fraction
    unit: str
    exact: bool
    relative_uncertainty: Fraction | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a constant needs a name")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("a constant needs a symbol")
        if not isinstance(self.unit, str):
            raise TypeError("unit must be a unit expression string")
        if not isinstance(self.exact, bool):
            raise TypeError("exact must be a boolean")
        if self.exact and self.relative_uncertainty is not None:
            raise ValueError(
                f"{self.name} cannot be both exact and uncertain; "
                "an exact constant has no uncertainty to state"
            )
        if not self.exact and self.relative_uncertainty is None:
            raise ValueError(
                f"{self.name} is measured, so it must carry an uncertainty; "
                "omitting it would present a measurement as a definition"
            )
        if self.relative_uncertainty is not None:
            if not (0 < self.relative_uncertainty < 1):
                raise ValueError("relative uncertainty must lie strictly between 0 and 1")
        # Fail here rather than at first use if the unit expression is nonsense.
        unit(self.unit)

    @property
    def quantity(self):
        """The constant as a :class:`~ultron_core.units.Quantity`."""
        from .units import Quantity  # local import keeps the module graph acyclic
        return Quantity(self.value, self.unit)

    @property
    def dimension(self):
        return unit(self.unit).dimension

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "symbol": self.symbol,
            "value": str(self.value),
            "unit": self.unit,
            "exact": self.exact,
            "relative_uncertainty": (None if self.relative_uncertainty is None
                                     else str(self.relative_uncertainty)),
            "note": self.note,
        }

    def __str__(self) -> str:
        status = "exact" if self.exact else f"measured ±{float(self.relative_uncertainty):.1e} rel."
        return f"{self.symbol} = {self.value} {self.unit} ({status})"


def _exact(text: str) -> Fraction:
    """Parse a decimal literal into an exact Fraction."""
    from .units import _parse_decimal
    return _parse_decimal(text, where="constant value")


#: The seven defining constants of the 2019 SI, plus definitions of convenience
#: that are exact by convention (standard gravity, standard atmosphere).
_EXACT: tuple[Constant, ...] = (
    Constant("speed of light in vacuum", "c", _exact("299792458"), "m/s", True,
             note="defining constant of the SI since 1983"),
    Constant("Planck constant", "h", _exact("6.62607015e-34"), "J*s", True,
             note="defining constant of the 2019 SI"),
    Constant("elementary charge", "e", _exact("1.602176634e-19"), "C", True,
             note="defining constant of the 2019 SI"),
    Constant("Boltzmann constant", "k_B", _exact("1.380649e-23"), "J/K", True,
             note="defining constant of the 2019 SI"),
    Constant("Avogadro constant", "N_A", _exact("6.02214076e23"), "1/mol", True,
             note="defining constant of the 2019 SI"),
    Constant("caesium hyperfine frequency", "dv_Cs", _exact("9192631770"), "Hz", True,
             note="defines the second"),
    Constant("luminous efficacy", "K_cd", _exact("683"), "lm/W", True,
             note="defines the candela"),
    Constant("standard gravity", "g_n", _exact("9.80665"), "m/s^2", True,
             note="exact by convention (CGPM 1901), not a measurement"),
    Constant("standard atmosphere", "atm", _exact("101325"), "Pa", True,
             note="exact by definition"),
    # Computed from the defining constants rather than copied from a table:
    # copying loses digits, and then the identity a test should check is false.
    Constant("molar gas constant", "R", _exact("6.02214076e23") * _exact("1.380649e-23"),
             "J/(mol*K)", True, note="N_A k_B, computed exactly from both factors"),
    Constant("Faraday constant", "F", _exact("6.02214076e23") * _exact("1.602176634e-19"),
             "C/mol", True, note="N_A e, computed exactly from both factors"),
)

#: Measured constants. Each carries the relative standard uncertainty from the
#: CODATA 2018 adjustment.
_MEASURED: tuple[Constant, ...] = (
    Constant("gravitational constant", "G", _exact("6.67430e-11"),
             "m^3/(kg*s^2)", False, _exact("2.2e-5"),
             note="the least precisely known constant in physics"),
    Constant("electron mass", "m_e", _exact("9.1093837015e-31"), "kg", False,
             _exact("3.0e-10")),
    Constant("proton mass", "m_p", _exact("1.67262192369e-27"), "kg", False,
             _exact("3.1e-10")),
    Constant("neutron mass", "m_n", _exact("1.67492749804e-27"), "kg", False,
             _exact("5.7e-10")),
    Constant("atomic mass constant", "u", _exact("1.66053906660e-27"), "kg", False,
             _exact("3.0e-10")),
    Constant("vacuum permittivity", "eps_0", _exact("8.8541878128e-12"),
             "F/m", False, _exact("1.5e-10"),
             note="measured since 2019: it follows from the fine-structure constant"),
    Constant("vacuum permeability", "mu_0", _exact("1.25663706212e-6"),
             "H/m", False, _exact("1.5e-10"),
             note="no longer exact: the 2019 SI decoupled it from the ampere"),
    Constant("fine-structure constant", "alpha", _exact("7.2973525693e-3"),
             "1", False, _exact("1.5e-10")),
    Constant("Bohr radius", "a_0", _exact("5.29177210903e-11"), "m", False,
             _exact("1.5e-10")),
    Constant("Rydberg constant", "R_inf", _exact("10973731.568160"), "1/m", False,
             _exact("1.9e-12")),
    Constant("Newtonian constant uncertainty carrier", "g_local",
             _exact("9.80665"), "m/s^2", False, _exact("1e-3"),
             note="placeholder for local gravity; the standard value is exact (g_n), "
                  "a local measurement is not"),
)


def _merge(*groups: Iterable[Constant]) -> tuple[Constant, ...]:
    merged: list[Constant] = []
    seen_names: set[str] = set()
    seen_symbols: set[str] = set()
    for group in groups:
        for constant in group:
            if constant.symbol in seen_symbols:
                raise ValueError(f"duplicate constant symbol {constant.symbol!r}")
            if constant.name in seen_names:
                raise ValueError(f"duplicate constant name {constant.name!r}")
            seen_symbols.add(constant.symbol)
            seen_names.add(constant.name)
            merged.append(constant)
    return tuple(merged)


#: Every constant, exact ones first.
CONSTANTS: tuple[Constant, ...] = _merge(_EXACT, _MEASURED)
EXACT_CONSTANTS: tuple[Constant, ...] = _merge(_EXACT)
MEASURED_CONSTANTS: tuple[Constant, ...] = _merge(_MEASURED)

_BY_SYMBOL = {constant.symbol: constant for constant in CONSTANTS}
_BY_NAME = {constant.name: constant for constant in CONSTANTS}


def lookup(identifier: str) -> Constant:
    """Find a constant by symbol or by name.

    Symbols are case-sensitive and deliberately so: ``c`` is the speed of light
    and ``C`` is the coulomb, ``h`` is Planck's constant and ``H`` is the henry.
    """
    if not isinstance(identifier, str) or not identifier.strip():
        raise UnknownConstant("constant lookup needs a symbol or name")
    key = identifier.strip()
    if key in _BY_SYMBOL:
        return _BY_SYMBOL[key]
    if key in _BY_NAME:
        return _BY_NAME[key]
    lowered = key.casefold()
    for name, constant in _BY_NAME.items():
        if name.casefold() == lowered:
            return constant
    raise UnknownConstant(f"no constant named or symbolised {identifier!r}")


def constants_matching(dimension) -> tuple[Constant, ...]:
    """Every constant with the given dimension, for generating problems."""
    return tuple(constant for constant in CONSTANTS if constant.dimension == dimension)


def describe() -> dict:
    """A summary suitable for a manifest: counts and the exact/measured split."""
    return {
        "total": len(CONSTANTS),
        "exact": len(EXACT_CONSTANTS),
        "measured": len(MEASURED_CONSTANTS),
        "symbols": [constant.symbol for constant in CONSTANTS],
        "source": "CODATA 2018 adjustment; the 2019 SI defining constants",
        "claim": "values are exact rationals; measured constants carry a relative "
                 "uncertainty and are not presented as exact",
    }
