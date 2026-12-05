"""Fluid mechanics, exact wherever the algebra is rational.

Fluids are usually taught as a graph-and-arrow subject, and the algebra is
nonetheless exact in more places than students expect:

    Q = Av                    exact
    A₁v₁ = A₂v₂               exact
    P + ½ρv² + ρgh = const    exact
    F₁/A₁ = F₂/A₂             exact (hydraulic press)
    F_b = ρ V g               exact
    Re = ρvd/μ                exact
    v = √(2gh)                inexact
    Q = πΔPr⁴/(8μL)           inexact (Hagen-Poiseuille, π)

So the continuity equation, Bernoulli's equation, buoyancy, the hydraulic press
and the Reynolds number can all be marked to the last digit; Torricelli's
efflux speed and viscous pipe flow cannot.

Bernoulli here is the *incompressible* form only. The compressible form needs
isentropic relations and logarithms, and a module that computed it with the
incompressible equation would produce plausible numbers that are wrong at Mach
0.3, which is exactly the failure this project exists to avoid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue

__all__ = [
    "buoyant_force",
    "BernoulliPoint",
    "FluidError",
    "bernoulli_constant",
    "bernoulli_pressure_drop",
    "continuity_speed",
    "darcy_weisbach_head_loss",
    "dynamic_pressure",
    "floating_fraction",
    "flow_regime",
    "flow_rate",
    "hagen_poiseuille_flow",
    "hydraulic_press_force",
    "hydraulic_press_area",
    "hydrostatic_pressure",
    "pressure",
    "reynolds_number",
    "terminal_velocity_drag",
    "torricelli_speed",
    "torricelli_speed_exact",
    "velocity_from_flow_rate",
]


class FluidError(ValueError):
    """A fluid-mechanics question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise FluidError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise FluidError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise FluidError(f"{where}: {value!r} is not exact") from None
    raise FluidError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise FluidError(f"{where}: must be positive")
    return result


def flow_rate(area, speed) -> Fraction:
    """``Q = Av``, exact."""
    return _positive(area, "area") * _exact(speed, "speed")


def velocity_from_flow_rate(flow, area) -> Fraction:
    """``v = Q/A``, exact."""
    return _exact(flow, "flow rate") / _positive(area, "area")


def continuity_speed(initial_area, initial_speed, final_area) -> Fraction:
    """``A₁v₁ = A₂v₂`` solved for the downstream speed, exact."""
    return flow_rate(initial_area, initial_speed) / _positive(final_area, "final area")


def pressure(force, area) -> Fraction:
    """``P = F/A``, exact."""
    return _exact(force, "force") / _positive(area, "area")


def hydrostatic_pressure(density, depth, gravity=None) -> Fraction:
    """``P = ρgh``, exact; ``g`` defaults to the exact standard gravity."""
    from .physical_constants import lookup

    g = lookup("standard gravity").value if gravity is None else _exact(gravity, "gravity")
    return _positive(density, "density") * g * _exact(depth, "depth")


def buoyant_force(density, volume, gravity=None) -> Fraction:
    """Archimedes: ``F = ρ V g``, exact."""
    from .physical_constants import lookup

    g = lookup("standard gravity").value if gravity is None else _exact(gravity, "gravity")
    return _positive(density, "density") * _exact(volume, "volume") * g


def floating_fraction(object_density, fluid_density) -> Fraction:
    """The fraction of a floating body's volume that sits below the surface, exact.

    This is Archimedes run backwards: the displaced volume carries the body's
    weight, so the submerged fraction is the ratio of densities. A body denser
    than the fluid does not float, which is an error rather than a fraction above
    one.
    """
    body = _positive(object_density, "object density")
    fluid = _positive(fluid_density, "fluid density")
    if body > fluid:
        raise FluidError(
            f"object density {body} exceeds fluid density {fluid}: the body sinks"
        )
    return body / fluid


def dynamic_pressure(density, speed) -> Fraction:
    """``½ρv²``, exact."""
    return _positive(density, "density") * _exact(speed, "speed") ** 2 / 2


@dataclass(frozen=True)
class BernoulliPoint:
    """One station of a streamline, with its exact Bernoulli constant."""

    pressure: Fraction
    speed: Fraction
    height: Fraction
    density: Fraction

    def __post_init__(self) -> None:
        if self.density <= 0:
            raise FluidError("density must be positive")
        if self.speed < 0:
            raise FluidError("speed cannot be negative")

    def constant(self) -> Fraction:
        """``P + ½ρv² + ρgh``, exact; the same value at every point on a streamline."""
        from .physical_constants import lookup

        g = lookup("standard gravity").value
        return self.pressure + self.density * self.speed ** 2 / 2 + self.density * g * self.height

    def static_pressure_from(self, other: "BernoulliPoint") -> Fraction:
        """Solve Bernoulli between two stations for this station's pressure."""
        from .physical_constants import lookup

        g = lookup("standard gravity").value
        drop = self.density * (self.speed ** 2 - other.speed ** 2) / 2
        lift = self.density * g * (self.height - other.height)
        return other.pressure - drop - lift


def bernoulli_constant(pressure_value, density, speed, height) -> Fraction:
    """The Bernoulli constant as a plain function, for callers avoiding dataclasses."""
    return BernoulliPoint(
        pressure=_exact(pressure_value, "pressure"),
        speed=_exact(speed, "speed"),
        height=_exact(height, "height"),
        density=_positive(density, "density"),
    ).constant()


def bernoulli_pressure_drop(density, upstream_speed, downstream_speed) -> Fraction:
    """Pressure fall for a horizontal pipe narrowing, exact."""
    rho = _positive(density, "density")
    return rho * (downstream_speed ** 2 - upstream_speed ** 2) / 2


def torricelli_speed_exact(height, gravity=None) -> Fraction:
    """``v² = 2gh`` - the exact quantity, before the square root."""
    from .physical_constants import lookup

    g = lookup("standard gravity").value if gravity is None else _exact(gravity, "gravity")
    return 2 * g * _exact(height, "height")


def torricelli_speed(height, gravity=None) -> InexactValue:
    """``v = √(2gh)``, inexact."""
    squared = torricelli_speed_exact(height, gravity)
    return InexactValue(
        f"sqrt({squared})", Fraction(math.sqrt(float(squared))).limit_denominator(10 ** 12), "m/s"
    )


def reynolds_number(density, speed, diameter, viscosity) -> Fraction:
    """``Re = ρvd/μ``, exact for given properties; the regime decision is a threshold."""
    return (
        _positive(density, "density")
        * _exact(speed, "speed")
        * _positive(diameter, "diameter")
        / _positive(viscosity, "viscosity")
    )


def flow_regime(density, speed, diameter, viscosity) -> str:
    """``laminar`` below 2000, ``transitional`` to 4000, ``turbulent`` above."""
    re_value = reynolds_number(density, speed, diameter, viscosity)
    if re_value < 2000:
        return "laminar"
    if re_value < 4000:
        return "transitional"
    return "turbulent"


def hagen_poiseuille_flow(pressure_drop, radius, length, viscosity) -> InexactValue:
    """``Q = πΔP r⁴/(8μL)``, inexact because of π."""
    dp = _positive(pressure_drop, "pressure drop")
    r = _positive(radius, "radius")
    ell = _positive(length, "length")
    mu = _positive(viscosity, "viscosity")
    magnitude = math.pi * float(dp) * float(r) ** 4 / (8 * float(mu) * float(ell))
    return InexactValue(
        f"pi*{dp}*{r}^4/(8*{mu}*{ell})",
        Fraction(magnitude).limit_denominator(10 ** 12),
        "m^3/s",
    )


def darcy_weisbach_head_loss(friction_factor, length, diameter, speed, gravity=None) -> Fraction:
    """``h_f = f (L/d) v²/(2g)``, exact when the friction factor is given.

    The friction factor itself is empirical, which is why it is an input here
    rather than something the module guesses from the Reynolds number.
    """
    from .physical_constants import lookup

    g = lookup("standard gravity").value if gravity is None else _exact(gravity, "gravity")
    f = _exact(friction_factor, "friction factor")
    return f * _positive(length, "length") / _positive(diameter, "diameter") * _exact(
        speed, "speed"
    ) ** 2 / (2 * g)


def hydraulic_press_force(input_force, input_area, output_area) -> Fraction:
    """``F₂ = F₁ A₂/A₁``, exact."""
    return _exact(input_force, "input force") * _positive(output_area, "output area") / _positive(
        input_area, "input area"
    )


def hydraulic_press_area(output_force, input_force, input_area) -> Fraction:
    """The output area needed to lift a given force, exact."""
    return _positive(input_area, "input area") * _positive(output_force, "output force") / _positive(
        input_force, "input force"
    )


def terminal_velocity_drag(mass, drag_coefficient, area, density, gravity=None) -> InexactValue:
    """``v_t = √(2mg/(ρ C_d A))``, inexact."""
    from .physical_constants import lookup

    g = lookup("standard gravity").value if gravity is None else _exact(gravity, "gravity")
    squared = 2 * _positive(mass, "mass") * g / (
        _positive(density, "density")
        * _positive(drag_coefficient, "drag coefficient")
        * _positive(area, "area")
    )
    return InexactValue(
        f"sqrt({squared})", Fraction(math.sqrt(float(squared))).limit_denominator(10 ** 12), "m/s"
    )
