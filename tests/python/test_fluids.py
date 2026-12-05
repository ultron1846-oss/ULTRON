"""Tests for fluid mechanics.

Oracles: continuity must conserve volumetric flow, Bernoulli's constant must be
the same at both ends of a streamline, and a floating body must displace its own
weight.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.fluids import (  # noqa: E402
    BernoulliPoint,
    FluidError,
    bernoulli_constant,
    buoyant_force,
    continuity_speed,
    floating_fraction,
    flow_rate,
    flow_regime,
    hydraulic_press_force,
    hydrostatic_pressure,
    pressure,
    reynolds_number,
    torricelli_speed,
    torricelli_speed_exact,
    velocity_from_flow_rate,
)


class ContinuityTest(unittest.TestCase):
    def test_flow_rate(self):
        self.assertEqual(flow_rate(2, 3), 6)

    def test_velocity(self):
        self.assertEqual(velocity_from_flow_rate(6, 2), 3)

    def test_flow_is_conserved(self):
        v2 = continuity_speed(4, 1, 2)
        self.assertEqual(flow_rate(4, 1), flow_rate(2, v2))

    def test_narrowing_increases_speed(self):
        self.assertGreater(continuity_speed(4, 1, 1), 1)

    def test_widening_decreases_speed(self):
        self.assertLess(continuity_speed(1, 4, 4), 4)

    def test_zero_area_rejected(self):
        with self.assertRaises(FluidError):
            flow_rate(0, 1)


class PressureTest(unittest.TestCase):
    def test_pressure(self):
        self.assertEqual(pressure(10, 2), 5)

    def test_hydrostatic(self):
        # rho g h at 1000 kg/m3, 10 m: 98135/999... exactly rho*g*h.
        expected = Fraction(1000) * Fraction(196133, 20000) * 10
        self.assertEqual(hydrostatic_pressure(1000, 10), expected)

    def test_depth_scales_pressure(self):
        self.assertEqual(hydrostatic_pressure(1000, 20), 2 * hydrostatic_pressure(1000, 10))

    def test_buoyant_force_is_weight_of_displaced_fluid(self):
        self.assertEqual(buoyant_force(1000, Fraction(1, 1000)),
                         Fraction(196133, 20000))

    def test_floating_fraction(self):
        self.assertEqual(floating_fraction("0.6", 1), Fraction(3, 5))

    def test_dense_body_sinks(self):
        with self.assertRaises(FluidError):
            floating_fraction(2, 1)

    def test_hydraulic_press(self):
        # Area ratio 100:1, so the force is multiplied by a hundred.
        self.assertEqual(hydraulic_press_force(100, Fraction(1, 1000), Fraction(1, 10)), 10000)


class BernoulliTest(unittest.TestCase):
    def test_constant_is_the_same_along_a_streamline(self):
        # Solve for the downstream pressure, then check the constants agree.
        upstream = BernoulliPoint(
            pressure=Fraction(101325), speed=Fraction(1), height=Fraction(0),
            density=Fraction(1000),
        )
        downstream = BernoulliPoint(
            pressure=Fraction(101325), speed=Fraction(3), height=Fraction(0),
            density=Fraction(1000),
        )
        downstream = BernoulliPoint(
            pressure=downstream.static_pressure_from(upstream),
            speed=downstream.speed, height=downstream.height, density=downstream.density,
        )
        self.assertEqual(upstream.constant(), downstream.constant())

    def test_faster_flow_means_lower_pressure(self):
        upstream = BernoulliPoint(Fraction(101325), Fraction(1), Fraction(0), Fraction(1000))
        downstream = BernoulliPoint(Fraction(101325), Fraction(2), Fraction(0), Fraction(1000))
        self.assertLess(downstream.static_pressure_from(upstream), upstream.pressure)

    def test_constant_function(self):
        self.assertEqual(
            bernoulli_constant(101325, 1000, 1, 0),
            Fraction(101325) + Fraction(1000) / 2,
        )

    def test_height_raises_pressure(self):
        low = BernoulliPoint(Fraction(0), Fraction(0), Fraction(0), Fraction(1000))
        high = BernoulliPoint(Fraction(0), Fraction(0), Fraction(10), Fraction(1000))
        self.assertGreater(high.constant(), low.constant())


class RegimeTest(unittest.TestCase):
    def test_reynolds(self):
        self.assertEqual(reynolds_number(1000, 2, Fraction(1, 10), Fraction(1, 1000)), 200000)

    def test_turbulent(self):
        self.assertEqual(flow_regime(1000, 2, Fraction(1, 10), Fraction(1, 1000)), "turbulent")

    def test_laminar(self):
        self.assertEqual(flow_regime(1000, Fraction(1, 100), Fraction(1, 1000), 1), "laminar")

    def test_transitional(self):
        # Re = 1000 * 2 * 1 / 1 = 2000, the lower edge of the transitional band.
        self.assertEqual(flow_regime(1000, 2, 1, 1), "transitional")


class TorricelliTest(unittest.TestCase):
    def test_squared_speed(self):
        self.assertEqual(torricelli_speed_exact(5), 10 * Fraction(196133, 20000))

    def test_speed_is_the_root(self):
        exact = torricelli_speed_exact(5)
        speed = torricelli_speed(5).as_float()
        self.assertAlmostEqual(speed ** 2, float(exact), places=6)

    def test_deeper_hole_is_faster(self):
        self.assertGreater(torricelli_speed(20).as_float(), torricelli_speed(5).as_float())


if __name__ == "__main__":
    unittest.main()
