"""Exact classical mechanics: kinematics, energy, momentum, collisions.

Physics is where a numeric answer is most tempting to fake, because almost any
real result is a decimal from a measurement. This module takes the opposite
position: it handles exactly the part of mechanics that is *arithmetic*, refuses
floats, and makes dimension checking obligatory rather than decorative.

What is exact here
------------------

With constant acceleration, ``s = u t + a t^2 / 2`` and ``v = u + a t`` are
rational functions of rational inputs. Energy ``m v^2 / 2``, momentum ``m v``,
work ``F d``, centripetal acceleration ``v^2 / r``, projectile range
``vx vy / (g/2)``: all rational. Collision outcomes are solutions of linear
systems over the rationals and are therefore exact too. Every one of those is
computed with :class:`~fractions.Fraction` end to end, and passing a ``float``
raises instead of silently losing the property the module exists to provide.

What is not exact, and says so
------------------------------

Anything with a square root or a pi: periods of oscillation, speeds from
energy conservation, angles. Those return :class:`InexactValue`, which carries
the exact rational expression it came from alongside a float, and is the only
place a float appears. ``sqrt(2)`` is not a number here; it is a symbol with a
value attached.

Dimensions are not optional
---------------------------

Every quantity carries a :class:`~ultron_core.units.Dimension`, so
``kinetic_energy(mass, velocity)`` refuses a velocity given in metres, and
``newton_second_law`` refuses a force that is not mass times acceleration. The
tests check one specific trap: force in newtons built from ``kg*m/s^2`` must be
accepted while a bare ``kg*m/s`` must not.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .units import Dimension, Quantity, Unit, quantity, unit

__all__ = [
    "Collision",
    "InexactValue",
    "MechanicsError",
    "Motion",
    "Projectile",
    "centripetal_acceleration",
    "collision_energy_loss",
    "elastic_collision",
    "gravitational_potential_energy",
    "impulse",
    "inelastic_collision",
    "kinetic_energy",
    "momentum",
    "motion",
    "net_force",
    "newton_second_law",
    "period_of_spring",
    "power",
    "projectile",
    "work",
]


class MechanicsError(ValueError):
    """A mechanics question is ill-posed or dimensionally inconsistent."""


def _exact(value, where: str) -> Fraction:
    """Accept int/Fraction/decimal string; refuse floats and non-numerics."""
    if isinstance(value, bool):
        raise MechanicsError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise MechanicsError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string "
            "so the result stays exact"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise MechanicsError(f"{where}: {value!r} is not an exact number") from None
    raise MechanicsError(f"{where}: expected a number, got {type(value).__name__}")


def _quantity(value, symbol: str, where: str) -> Quantity:
    """Coerce ``(value, symbol)`` or an existing Quantity, checking the dimension."""
    if isinstance(value, Quantity):
        return value
    if isinstance(value, (int, Fraction, str)) and not isinstance(value, bool):
        return quantity(_exact(value, where), symbol)
    if isinstance(value, tuple):
        if len(value) != 2:
            raise MechanicsError(f"{where}: expected (magnitude, unit string)")
        magnitude, symbol_text = value
        return quantity(_exact(magnitude, where), symbol_text)
    raise MechanicsError(f"{where}: expected a quantity, got {type(value).__name__}")


def _require(actual: Quantity, expected: Dimension, where: str) -> Quantity:
    if actual.dimension != expected:
        raise MechanicsError(
            f"{where}: expected dimension {expected}, got {actual.dimension} "
            f"from {actual}"
        )
    return actual


#: Dimensions used repeatedly, spelled once.
_LENGTH = unit("m").dimension
_TIME = unit("s").dimension
_MASS = unit("kg").dimension
_VELOCITY = unit("m/s").dimension
_ACCELERATION = unit("m/s^2").dimension
_FORCE = unit("N").dimension
_ENERGY = unit("J").dimension
_POWER = unit("W").dimension
_MOMENTUM = unit("kg*m/s").dimension


@dataclass(frozen=True)
class InexactValue:
    """A value that is not rational, kept honest about it.

    ``expression`` says where it came from (``"sqrt(2)"``, ``"2*pi*sqrt(m/k)"``)
    and ``approx`` is a float for display. Any further arithmetic should go back
    to the exact form, not to ``approx``.
    """

    expression: str
    approx: Fraction
    unit_symbol: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise MechanicsError("an inexact value needs an expression")
        if not isinstance(self.approx, Fraction):
            raise TypeError("approx must be a Fraction, so it is at least reproducible")

    def __str__(self) -> str:
        suffix = f" {self.unit_symbol}" if self.unit_symbol else ""
        return f"{self.expression} ~= {float(self.approx):.6g}{suffix}"

    def as_float(self) -> float:
        return float(self.approx)


@dataclass(frozen=True)
class Motion:
    """Constant-acceleration motion: displacement, final velocity, and consistency."""

    initial_velocity: Quantity
    acceleration: Quantity
    time: Quantity
    displacement: Quantity
    final_velocity: Quantity

    def __post_init__(self) -> None:
        if self.time.si_value < 0:
            raise MechanicsError("elapsed time cannot be negative")

    def average_velocity(self) -> Quantity:
        """Mean velocity over the interval: exact, and equal to the midpoint."""
        return quantity(
            (self.initial_velocity.si_value + self.final_velocity.si_value) / 2,
            "m/s",
        )

    def __str__(self) -> str:
        return (
            f"s = {self.displacement}, v = {self.final_velocity} "
            f"after {self.time}"
        )


def motion(
    initial_velocity,
    acceleration,
    time,
    *,
    initial_position=None,
) -> Motion:
    """Solve constant-acceleration kinematics exactly.

    ``s = u t + a t^2 / 2`` and ``v = u + a t``, with every step dimension-checked.
    A nonzero ``initial_position`` shifts the displacement, not the velocity.
    """
    u = _require(_quantity(initial_velocity, "m/s", "initial velocity"),
                 _VELOCITY, "initial velocity")
    a = _require(_quantity(acceleration, "m/s^2", "acceleration"),
                 _ACCELERATION, "acceleration")
    t = _require(_quantity(time, "s", "time"), _TIME, "time")
    if t.si_value < 0:
        raise MechanicsError("elapsed time cannot be negative")
    u_value = u.si_value
    a_value = a.si_value
    t_value = t.si_value
    displacement = u_value * t_value + a_value * t_value * t_value / 2
    final_velocity = u_value + a_value * t_value
    if initial_position is not None:
        start = _require(_quantity(initial_position, "m", "initial position"),
                         _LENGTH, "initial position")
        displacement = start.si_value + displacement
    return Motion(
        initial_velocity=u,
        acceleration=a,
        time=t,
        displacement=quantity(displacement, "m"),
        final_velocity=quantity(final_velocity, "m/s"),
    )


def newton_second_law(force, mass):
    """Acceleration from a force and a mass: ``a = F / m``."""
    f = _require(_quantity(force, "N", "force"), _FORCE, "force")
    m = _require(_quantity(mass, "kg", "mass"), _MASS, "mass")
    if m.si_value == 0:
        raise MechanicsError("a massless body has no well-defined acceleration")
    return quantity(f.si_value / m.si_value, "m/s^2")


def net_force(forces: Iterable) -> Quantity:
    """Vector sum along one axis, refusing to add incompatible dimensions.

    This is a one-dimensional sum by design: a full vector sum belongs with the
    multivariable work, and pretending scalar addition is vector addition is how
    physics code produces wrong answers confidently.
    """
    total = Fraction(0)
    reference: Unit | None = None
    for index, force in enumerate(forces):
        f = _require(_quantity(force, "N", f"force {index}"), _FORCE, f"force {index}")
        if reference is None:
            reference = f.unit
        total += f.si_value
    if reference is None:
        raise MechanicsError("net_force needs at least one force")
    return quantity(total, reference)


def kinetic_energy(mass, velocity) -> Quantity:
    """``m v^2 / 2``, exact."""
    m = _require(_quantity(mass, "kg", "mass"), _MASS, "mass")
    v = _require(_quantity(velocity, "m/s", "velocity"), _VELOCITY, "velocity")
    return quantity(m.si_value * v.si_value * v.si_value / 2, "J")


def gravitational_potential_energy(mass, height, gravity=("9.81", "m/s^2")) -> Quantity:
    """``m g h`` with a stated local gravity; the default is the standard 9.81.

    The default is a *conventional* value, not a measurement of wherever the
    problem is set, so tests and callers that care should pass their own.
    """
    m = _require(_quantity(mass, "kg", "mass"), _MASS, "mass")
    h = _require(_quantity(height, "m", "height"), _LENGTH, "height")
    g = _require(_quantity(gravity, "m/s^2", "gravity"), _ACCELERATION, "gravity")
    return quantity(m.si_value * g.si_value * h.si_value, "J")


def work(force, displacement) -> Quantity:
    """Work along the direction of motion: ``F d``."""
    f = _require(_quantity(force, "N", "force"), _FORCE, "force")
    d = _require(_quantity(displacement, "m", "displacement"), _LENGTH, "displacement")
    return quantity(f.si_value * d.si_value, "J")


def power(work_done, time) -> Quantity:
    """``W / t``."""
    w = _require(_quantity(work_done, "J", "work"), _ENERGY, "work")
    t = _require(_quantity(time, "s", "time"), _TIME, "time")
    if t.si_value == 0:
        raise MechanicsError("power over zero time is undefined")
    return quantity(w.si_value / t.si_value, "W")


def momentum(mass, velocity) -> Quantity:
    m = _require(_quantity(mass, "kg", "mass"), _MASS, "mass")
    v = _require(_quantity(velocity, "m/s", "velocity"), _VELOCITY, "velocity")
    return quantity(m.si_value * v.si_value, "kg*m/s")


def impulse(force, time) -> Quantity:
    f = _require(_quantity(force, "N", "force"), _FORCE, "force")
    t = _require(_quantity(time, "s", "time"), _TIME, "time")
    return quantity(f.si_value * t.si_value, "kg*m/s")


def centripetal_acceleration(speed, radius) -> Quantity:
    v = _require(_quantity(speed, "m/s", "speed"), _VELOCITY, "speed")
    r = _require(_quantity(radius, "m", "radius"), _LENGTH, "radius")
    if r.si_value <= 0:
        raise MechanicsError("radius must be positive")
    return quantity(v.si_value * v.si_value / r.si_value, "m/s^2")


@dataclass(frozen=True)
class Collision:
    """A one-dimensional collision outcome with both invariants stated.

    ``momentum_before`` and ``momentum_after`` are equal by construction, and the
    tests recompute both from the velocities rather than trusting the constructor.
    """

    mass_a: Quantity
    mass_b: Quantity
    velocity_a_before: Quantity
    velocity_b_before: Quantity
    velocity_a_after: Quantity
    velocity_b_after: Quantity
    elastic: bool

    def momentum_before(self) -> Quantity:
        total = (
            self.mass_a.si_value * self.velocity_a_before.si_value
            + self.mass_b.si_value * self.velocity_b_before.si_value
        )
        return quantity(total, "kg*m/s")

    def momentum_after(self) -> Quantity:
        total = (
            self.mass_a.si_value * self.velocity_a_after.si_value
            + self.mass_b.si_value * self.velocity_b_after.si_value
        )
        return quantity(total, "kg*m/s")

    def kinetic_energy_before(self) -> Quantity:
        total = (
            self.mass_a.si_value * self.velocity_a_before.si_value ** 2
            + self.mass_b.si_value * self.velocity_b_before.si_value ** 2
        ) / 2
        return quantity(total, "J")

    def kinetic_energy_after(self) -> Quantity:
        total = (
            self.mass_a.si_value * self.velocity_a_after.si_value ** 2
            + self.mass_b.si_value * self.velocity_b_after.si_value ** 2
        ) / 2
        return quantity(total, "J")

    def relative_velocity_before(self) -> Quantity:
        return quantity(
            self.velocity_a_before.si_value - self.velocity_b_before.si_value, "m/s"
        )

    def relative_velocity_after(self) -> Quantity:
        return quantity(
            self.velocity_a_after.si_value - self.velocity_b_after.si_value, "m/s"
        )

    def is_consistent(self) -> bool:
        """Momentum must be conserved; for elastic collisions so must energy."""
        if self.momentum_before().si_value != self.momentum_after().si_value:
            return False
        if self.elastic:
            return self.kinetic_energy_before().si_value == self.kinetic_energy_after().si_value
        return self.kinetic_energy_after().si_value <= self.kinetic_energy_before().si_value

    def __str__(self) -> str:
        kind = "elastic" if self.elastic else "inelastic"
        return (
            f"{kind} collision: "
            f"a {self.velocity_a_before} -> {self.velocity_a_after}, "
            f"b {self.velocity_b_before} -> {self.velocity_b_after}"
        )


def _masses_and_velocities(mass_a, mass_b, velocity_a, velocity_b):
    ma = _require(_quantity(mass_a, "kg", "mass a"), _MASS, "mass a")
    mb = _require(_quantity(mass_b, "kg", "mass b"), _MASS, "mass b")
    va = _require(_quantity(velocity_a, "m/s", "velocity a"), _VELOCITY, "velocity a")
    vb = _require(_quantity(velocity_b, "m/s", "velocity b"), _VELOCITY, "velocity b")
    if ma.si_value <= 0 or mb.si_value <= 0:
        raise MechanicsError("masses must be positive")
    return ma, mb, va, vb


def elastic_collision(mass_a, mass_b, velocity_a, velocity_b) -> Collision:
    """One-dimensional perfectly elastic collision, exact over the rationals.

    ``v1' = ((m1 - m2) v1 + 2 m2 v2) / (m1 + m2)`` and its symmetric partner.
    Momentum and kinetic energy are both conserved exactly, which the constructor
    result can be checked against rather than assumed.
    """
    ma, mb, va, vb = _masses_and_velocities(mass_a, mass_b, velocity_a, velocity_b)
    total = ma.si_value + mb.si_value
    va_after = ((ma.si_value - mb.si_value) * va.si_value
                + 2 * mb.si_value * vb.si_value) / total
    vb_after = ((mb.si_value - ma.si_value) * vb.si_value
                + 2 * ma.si_value * va.si_value) / total
    return Collision(
        mass_a=ma, mass_b=mb,
        velocity_a_before=va, velocity_b_before=vb,
        velocity_a_after=quantity(va_after, "m/s"),
        velocity_b_after=quantity(vb_after, "m/s"),
        elastic=True,
    )


def inelastic_collision(mass_a, mass_b, velocity_a, velocity_b) -> Collision:
    """Perfectly inelastic collision: the bodies move together afterwards."""
    ma, mb, va, vb = _masses_and_velocities(mass_a, mass_b, velocity_a, velocity_b)
    combined = (
        ma.si_value * va.si_value + mb.si_value * vb.si_value
    ) / (ma.si_value + mb.si_value)
    return Collision(
        mass_a=ma, mass_b=mb,
        velocity_a_before=va, velocity_b_before=vb,
        velocity_a_after=quantity(combined, "m/s"),
        velocity_b_after=quantity(combined, "m/s"),
        elastic=False,
    )


def collision_energy_loss(collision: Collision) -> Quantity:
    """Kinetic energy converted to other forms; zero for an elastic collision."""
    if not isinstance(collision, Collision):
        raise MechanicsError("expected a Collision")
    lost = collision.kinetic_energy_before().si_value - collision.kinetic_energy_after().si_value
    if lost < 0:
        raise MechanicsError("kinetic energy increased, which is impossible here")
    return quantity(lost, "J")


@dataclass(frozen=True)
class Projectile:
    """Projectile motion analysed with exact rational arithmetic.

    Range, peak height and flight time are rational when the launch is given as
    components, because gravity is taken as constant. The apex *velocity* is
    horizontal, so it is exact too; only the angle at an apex would not be.
    """

    horizontal_velocity: Quantity
    vertical_velocity: Quantity
    gravity: Quantity
    flight_time: Quantity
    range: Quantity
    peak_height: Quantity

    def __post_init__(self) -> None:
        if self.gravity.si_value <= 0:
            raise MechanicsError("gravity must be positive")

    def apex_speed(self) -> Quantity:
        return quantity(abs(self.horizontal_velocity.si_value), "m/s")

    def __str__(self) -> str:
        return (
            f"range {self.range}, peak {self.peak_height}, "
            f"flight {self.flight_time}"
        )


def projectile(horizontal_velocity, vertical_velocity, gravity=("9.81", "m/s^2")) -> Projectile:
    """Launch from ground level with horizontal and vertical velocity components.

    Taking components rather than an angle keeps the result rational: an angle
    such as 30 degrees would drag in irrational sines, and this module refuses to
    hide that behind a float.
    """
    vx = _require(_quantity(horizontal_velocity, "m/s", "horizontal velocity"),
                  _VELOCITY, "horizontal velocity")
    vy = _require(_quantity(vertical_velocity, "m/s", "vertical velocity"),
                  _VELOCITY, "vertical velocity")
    g = _require(_quantity(gravity, "m/s^2", "gravity"), _ACCELERATION, "gravity")
    if g.si_value <= 0:
        raise MechanicsError("gravity must be positive")
    if vy.si_value <= 0:
        raise MechanicsError("a ground-level launch needs an upward component")
    flight = 2 * vy.si_value / g.si_value
    return Projectile(
        horizontal_velocity=vx,
        vertical_velocity=vy,
        gravity=g,
        flight_time=quantity(flight, "s"),
        range=quantity(vx.si_value * flight, "m"),
        peak_height=quantity(vy.si_value ** 2 / (2 * g.si_value), "m"),
    )


def period_of_spring(mass, stiffness) -> InexactValue:
    """Period of a mass on a spring: ``2 pi sqrt(m/k)``.

    Irrational because of pi, so it returns :class:`InexactValue` with the exact
    ratio ``m/k`` recorded. ``sqrt`` is approximated from that ratio only.
    """
    m = _require(_quantity(mass, "kg", "mass"), _MASS, "mass")
    k = _quantity(stiffness, "N/m", "stiffness")
    expected = unit("N/m").dimension
    if k.dimension != expected:
        raise MechanicsError(f"stiffness must have dimension {expected}, got {k.dimension}")
    if m.si_value <= 0 or k.si_value <= 0:
        raise MechanicsError("mass and stiffness must be positive")
    ratio = m.si_value / k.si_value
    import math

    approx = Fraction(math.tau * math.sqrt(float(ratio))).limit_denominator(10 ** 9)
    return InexactValue(
        expression=f"2*pi*sqrt({ratio})",
        approx=approx,
        unit_symbol="s",
    )
