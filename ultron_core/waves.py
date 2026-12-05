"""Exact wave optics and acoustics.

Angles are almost never rational, but the quantities that *decide* things are:
``sin θc = n2/n1``, ``1/f = 1/do + 1/di``, ``f_n = n f_1``, ``λ_n = 2L/n``,
``Δf = |f1 - f2|``, and the Doppler shift, which is a ratio of speeds. So this
module computes the arithmetic exactly and refuses to pretend it has an angle
when it has a sine.

The rule:

* exact - refractive index from speed, the *sine* of a critical angle and
  therefore the total-internal-reflection decision, thin-lens and mirror imaging,
  magnifications, lens powers including combinations, fringe spacing, Doppler
  shifts, beat frequencies, harmonic series, standing-wave wavelengths;
* inexact - an angle in degrees, an intensity level in decibels, a diffracted
  angle: anything that needs ``asin``, ``atan`` or ``log``.

The tests check the imaging equation and Snell's law as equalities through
:func:`check_image_equation` and :func:`check_snell`, which re-evaluate the
relations from the returned values rather than trusting the solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "Lens",
    "WavesError",
    "beat_frequency",
    "check_image_equation",
    "check_snell",
    "combined_lenses",
    "critical_angle_sine",
    "doppler",
    "fringe_spacing",
    "harmonic_frequency",
    "image_distance",
    "intensity_level_db",
    "lens_power",
    "magnification",
    "refractive_index",
    "snell_sine",
    "sound_wavelength",
    "standing_wave_wavelength",
    "total_internal_reflection",
    "wave_speed",
]

#: c is exact by definition, which makes every refractive index from a measured
#: speed an exact ratio of an exact and a measured number.
SPEED_OF_LIGHT = lookup("speed of light in vacuum").value


class WavesError(ValueError):
    """A wave or optics question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise WavesError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise WavesError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string "
            "so relations stay exact"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise WavesError(f"{where}: {value!r} is not an exact number") from None
    raise WavesError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise WavesError(f"{where}: must be positive")
    return result


def refractive_index(speed_in_medium) -> Fraction:
    """``n = c / v``, exact when the speed is."""
    speed = _positive(speed_in_medium, "speed")
    if speed > SPEED_OF_LIGHT:
        raise WavesError("nothing travels faster than light in vacuum")
    return SPEED_OF_LIGHT / speed


def snell_sine(incident_index, refracted_index, incident_sine) -> Fraction:
    """``n1 sin θ1 = n2 sin θ2`` solved for ``sin θ2``, exact.

    Returning the sine rather than an angle is deliberate: ``sin θ2`` is rational
    whenever the inputs are, and ``θ2`` is not. A caller who needs degrees should
    ask for them explicitly and accept an approximation.
    """
    n1 = _positive(incident_index, "incident index")
    n2 = _positive(refracted_index, "refracted index")
    sine = _exact(incident_sine, "incident sine")
    if sine < 0 or sine > 1:
        raise WavesError("a sine must lie in [0, 1]")
    return n1 * sine / n2


def critical_angle_sine(incident_index, refracted_index) -> Fraction:
    """``sin θc = n2 / n1``: exact, and rejects total internal reflection cases."""
    n1 = _positive(incident_index, "incident index")
    n2 = _positive(refracted_index, "refracted index")
    if n1 <= n2:
        raise WavesError(
            f"no critical angle when n1 ({n1}) <= n2 ({n2}); light refracts out"
        )
    return n2 / n1


def total_internal_reflection(incident_index, refracted_index, incident_sine) -> bool:
    """Decide total internal reflection exactly by comparing sines.

    This is the useful production of the sine form: whether light escapes is a
    rational comparison, so the answer is a boolean rather than a rounded angle.
    """
    n1 = _positive(incident_index, "incident index")
    n2 = _positive(refracted_index, "refracted index")
    sine = _exact(incident_sine, "incident sine")
    if sine < 0 or sine > 1:
        raise WavesError("a sine must lie in [0, 1]")
    return n1 > n2 and sine > n2 / n1


def check_snell(incident_index, refracted_index, incident_sine, refracted_sine) -> bool:
    """Verify ``n1 sin θ1 = n2 sin θ2`` from the values themselves."""
    left = _positive(incident_index, "incident index") * _exact(incident_sine, "sin1")
    right = _positive(refracted_index, "refracted index") * _exact(refracted_sine, "sin2")
    return left == right


@dataclass(frozen=True)
class Lens:
    """A thin lens or mirror with a focal length, and its imaging result."""

    focal_length: Fraction
    object_distance: Fraction
    image_distance: Fraction
    magnification: Fraction

    def __post_init__(self) -> None:
        if self.focal_length == 0:
            raise WavesError("a focal length cannot be zero")
        if self.object_distance <= 0:
            raise WavesError("object distance must be positive")

    @property
    def is_real_image(self) -> bool:
        """A positive image distance means a real image in this sign convention."""
        return self.image_distance > 0

    @property
    def is_inverted(self) -> bool:
        return self.magnification < 0

    def power(self) -> Fraction:
        """Lens power in dioptres, ``1/f`` with f in metres."""
        return 1 / self.focal_length

    def __str__(self) -> str:
        kind = "real" if self.is_real_image else "virtual"
        return (f"f={float(self.focal_length):.4g} m, image at "
                f"{float(self.image_distance):.4g} m ({kind}), "
                f"m={float(self.magnification):.4g}")


def image_distance(focal_length, object_distance) -> Fraction:
    """``1/f = 1/do + 1/di`` solved for ``di``, exact.

    ``di = do f / (do - f)``. An object at the focal point has no image at all,
    which is rejected rather than returning infinity.
    """
    f = _exact(focal_length, "focal length")
    do = _positive(object_distance, "object distance")
    if f == 0:
        raise WavesError("a focal length cannot be zero")
    if do == f:
        raise WavesError("an object at the focal point forms no image")
    return do * f / (do - f)


def magnification(object_distance, image_distance_value) -> Fraction:
    """``m = -di/do``, exact; negative means inverted."""
    do = _positive(object_distance, "object distance")
    di = _exact(image_distance_value, "image distance")
    return -di / do


def check_image_equation(focal_length, object_distance, image_distance_value) -> bool:
    """Verify ``1/f = 1/do + 1/di`` exactly."""
    f = _exact(focal_length, "focal length")
    do = _positive(object_distance, "object distance")
    di = _exact(image_distance_value, "image distance")
    if f == 0 or do == 0 or di == 0:
        return False
    return 1 / f == 1 / do + 1 / di


def lens_power(focal_length) -> Fraction:
    """Dioptres: ``1/f`` for f in metres."""
    f = _exact(focal_length, "focal length")
    if f == 0:
        raise WavesError("a focal length cannot be zero")
    return 1 / f


def combined_lenses(first_focal, second_focal) -> Fraction:
    """Two thin lenses in contact: ``1/f = 1/f1 + 1/f2``, exact."""
    f1 = _exact(first_focal, "first focal length")
    f2 = _exact(second_focal, "second focal length")
    if f1 == 0 or f2 == 0:
        raise WavesError("focal lengths cannot be zero")
    return 1 / (1 / f1 + 1 / f2)


def fringe_spacing(wavelength, screen_distance, slit_separation) -> Fraction:
    """Double-slit fringe spacing ``λ L / d``, exact."""
    lam = _positive(wavelength, "wavelength")
    length = _positive(screen_distance, "screen distance")
    spacing = _positive(slit_separation, "slit separation")
    return lam * length / spacing


def doppler(emitted_frequency, source_speed, observer_speed, *, speed, approaching=True):
    """Doppler shift for sound: ``f' = f (v ± vo) / (v ∓ vs)``, exact.

    ``approaching`` selects the signs together, because mixing them is the classic
    error and a boolean makes the intent explicit.
    """
    frequency = _positive(emitted_frequency, "emitted frequency")
    medium = _positive(speed, "speed of sound")
    source = _exact(source_speed, "source speed")
    observer = _exact(observer_speed, "observer speed")
    if abs(source) >= medium:
        raise WavesError("a source cannot reach the speed of sound here")
    if abs(observer) >= medium:
        raise WavesError("an observer cannot reach the speed of sound here")
    if approaching:
        return frequency * (medium + observer) / (medium - source)
    return frequency * (medium - observer) / (medium + source)


def beat_frequency(first, second) -> Fraction:
    """``|f1 - f2|``, exact."""
    return abs(_exact(first, "first frequency") - _exact(second, "second frequency"))


def wave_speed(frequency, wavelength) -> Fraction:
    """``v = f λ``, exact."""
    return _positive(frequency, "frequency") * _positive(wavelength, "wavelength")


def sound_wavelength(speed, frequency) -> Fraction:
    """``λ = v / f``, exact."""
    return _positive(speed, "speed") / _positive(frequency, "frequency")


def harmonic_frequency(fundamental, number) -> Fraction:
    """The n-th harmonic of a string or open pipe: ``n f1``, exact."""
    base = _positive(fundamental, "fundamental frequency")
    if isinstance(number, bool) or not isinstance(number, int):
        raise WavesError("harmonic number must be an int")
    if number < 1:
        raise WavesError("harmonic numbers start at 1")
    return base * number


def standing_wave_wavelength(length, number) -> Fraction:
    """Wavelength of the n-th standing wave on a string of fixed length: ``2L/n``."""
    span = _positive(length, "length")
    if isinstance(number, bool) or not isinstance(number, int):
        raise WavesError("mode number must be an int")
    if number < 1:
        raise WavesError("mode numbers start at 1")
    return 2 * span / number


def intensity_level_db(intensity, reference=Fraction("1e-12")) -> InexactValue:
    """``10 log10(I/I0)`` decibels - logarithmic, so reported as inexact."""
    value = _positive(intensity, "intensity")
    floor = _positive(reference, "reference intensity")
    decibels = 10 * math.log10(float(value / floor))
    return InexactValue(
        f"10*log10(I/{floor})",
        Fraction(decibels).limit_denominator(10 ** 9),
        "dB",
    )
