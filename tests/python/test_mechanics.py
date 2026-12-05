"""Tests for exact classical mechanics.

The oracles are the conservation laws themselves, recomputed in the tests from
the raw velocities rather than from the module's own helper methods, plus the
closed-form kinematics solved by hand.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.mechanics import (  # noqa: E402
    Collision,
    InexactValue,
    MechanicsError,
    centripetal_acceleration,
    collision_energy_loss,
    elastic_collision,
    gravitational_potential_energy,
    impulse,
    inelastic_collision,
    kinetic_energy,
    momentum,
    motion,
    net_force,
    newton_second_law,
    period_of_spring,
    power,
    projectile,
    work,
)


def total_momentum(m1, v1, m2, v2):
    """Independent momentum sum from raw numbers."""
    return Fraction(m1) * Fraction(v1) + Fraction(m2) * Fraction(v2)


def total_kinetic(m1, v1, m2, v2):
    return (Fraction(m1) * Fraction(v1) ** 2 + Fraction(m2) * Fraction(v2) ** 2) / 2


class KinematicsTest(unittest.TestCase):
    def test_from_rest_under_constant_acceleration(self):
        result = motion(0, 2, 3)
        self.assertEqual(result.displacement.si_value, 9)
        self.assertEqual(result.final_velocity.si_value, 6)

    def test_with_initial_velocity(self):
        result = motion(5, 2, 3)
        self.assertEqual(result.displacement.si_value, Fraction(15) + 9)
        self.assertEqual(result.final_velocity.si_value, 11)

    def test_deceleration(self):
        result = motion(10, -2, 4)
        self.assertEqual(result.displacement.si_value, Fraction(40) - 16)
        self.assertEqual(result.final_velocity.si_value, 2)

    def test_zero_time_gives_no_displacement(self):
        result = motion(7, 3, 0)
        self.assertEqual(result.displacement.si_value, 0)
        self.assertEqual(result.final_velocity.si_value, 7)

    def test_negative_time_raises(self):
        with self.assertRaises(MechanicsError):
            motion(0, 1, -1)

    def test_average_velocity_is_midpoint(self):
        result = motion(0, 2, 3)
        self.assertEqual(result.average_velocity().si_value, 3)

    def test_units_are_converted_to_si(self):
        # 36 km/h is 10 m/s; after 6 s at 1 m/s^2 that is 16 m/s.
        result = motion(("36", "km/h"), 1, 6)
        self.assertEqual(result.final_velocity.si_value, 16)

    def test_initial_position_shifts_displacement(self):
        shifted = motion(0, 2, 3, initial_position=100)
        self.assertEqual(shifted.displacement.si_value, 109)

    def test_velocity_dimension_enforced(self):
        with self.assertRaises(MechanicsError):
            motion((3, "m"), 1, 1)

    def test_acceleration_dimension_enforced(self):
        with self.assertRaises(MechanicsError):
            motion(0, (1, "m/s"), 1)

    def test_time_dimension_enforced(self):
        with self.assertRaises(MechanicsError):
            motion(0, 1, (2, "m"))

    def test_float_refused(self):
        with self.assertRaises(MechanicsError):
            motion(0.5, 1, 1)

    def test_bool_refused(self):
        with self.assertRaises(MechanicsError):
            motion(True, 1, 1)

    def test_non_numeric_refused(self):
        with self.assertRaises(MechanicsError):
            motion(None, 1, 1)

    def test_bad_tuple_refused(self):
        with self.assertRaises(MechanicsError):
            motion((1,), 1, 1)

    def test_render_includes_both_values(self):
        text = str(motion(0, 2, 3))
        self.assertIn("s =", text)
        self.assertIn("v =", text)


class ForceTest(unittest.TestCase):
    def test_newton_second_law(self):
        self.assertEqual(newton_second_law(10, 2).si_value, 5)

    def test_zero_mass_raises(self):
        with self.assertRaises(MechanicsError):
            newton_second_law(10, 0)

    def test_force_dimension_enforced(self):
        # kg*m/s is momentum, not force: the classic trap.
        with self.assertRaises(MechanicsError):
            newton_second_law((10, "kg*m/s"), 2)

    def test_force_from_components_accepted(self):
        self.assertEqual(newton_second_law((10, "kg*m/s^2"), 2).si_value, 5)

    def test_net_force_sums(self):
        self.assertEqual(net_force([3, 4, -2]).si_value, 5)

    def test_net_force_empty_raises(self):
        with self.assertRaises(MechanicsError):
            net_force([])

    def test_net_force_rejects_wrong_dimension(self):
        with self.assertRaises(MechanicsError):
            net_force([3, (1, "J")])

    def test_centripetal_acceleration(self):
        self.assertEqual(centripetal_acceleration(10, 5).si_value, 20)

    def test_centripetal_zero_radius_raises(self):
        with self.assertRaises(MechanicsError):
            centripetal_acceleration(10, 0)


class EnergyTest(unittest.TestCase):
    def test_kinetic_energy(self):
        self.assertEqual(kinetic_energy(2, 3).si_value, 9)

    def test_kinetic_energy_is_quadratic(self):
        self.assertEqual(
            kinetic_energy(2, 6).si_value,
            4 * kinetic_energy(2, 3).si_value,
        )

    def test_potential_energy(self):
        self.assertEqual(
            gravitational_potential_energy(2, 5, ("10", "m/s^2")).si_value, 100
        )

    def test_potential_energy_default_gravity_is_9_81(self):
        self.assertEqual(
            gravitational_potential_energy(1, 1).si_value, Fraction("9.81")
        )

    def test_work(self):
        self.assertEqual(work(10, 3).si_value, 30)

    def test_power(self):
        self.assertEqual(power(30, 3).si_value, 10)

    def test_power_over_zero_time_raises(self):
        with self.assertRaises(MechanicsError):
            power(30, 0)

    def test_work_dimension_enforced(self):
        with self.assertRaises(MechanicsError):
            work((10, "N"), (3, "s"))

    def test_momentum(self):
        self.assertEqual(momentum(2, 3).si_value, 6)

    def test_impulse(self):
        self.assertEqual(impulse(4, 3).si_value, 12)

    def test_impulse_is_change_in_momentum(self):
        # F t = m v for a body accelerated from rest.
        self.assertEqual(impulse(10, 2).si_value, momentum(4, 5).si_value)

    def test_energy_no_float_leaks(self):
        for result in (
            kinetic_energy(2, 3),
            gravitational_potential_energy(2, 5),
            work(10, 3),
        ):
            self.assertIsInstance(result.si_value, Fraction)


class ElasticCollisionTest(unittest.TestCase):
    def test_equal_masses_exchange_velocities(self):
        result = elastic_collision(1, 1, 2, 0)
        self.assertEqual(result.velocity_a_after.si_value, 0)
        self.assertEqual(result.velocity_b_after.si_value, 2)

    def test_momentum_conserved_independently(self):
        result = elastic_collision(3, 5, 4, -2)
        before = total_momentum(3, 4, 5, -2)
        after = total_momentum(
            3, result.velocity_a_after.si_value, 5, result.velocity_b_after.si_value
        )
        self.assertEqual(before, after)

    def test_kinetic_energy_conserved_independently(self):
        result = elastic_collision(3, 5, 4, -2)
        before = total_kinetic(3, 4, 5, -2)
        after = total_kinetic(
            3, result.velocity_a_after.si_value, 5, result.velocity_b_after.si_value
        )
        self.assertEqual(before, after)

    def test_relative_velocity_reverses(self):
        result = elastic_collision(2, 7, 3, -1)
        self.assertEqual(
            result.relative_velocity_after().si_value,
            -result.relative_velocity_before().si_value,
        )

    def test_heavy_target_stops_light_body(self):
        result = elastic_collision(1, 1000, 5, 0)
        self.assertLess(result.velocity_a_after.si_value, 0)

    def test_is_consistent(self):
        self.assertTrue(elastic_collision(3, 5, 4, -2).is_consistent())

    def test_no_energy_loss(self):
        self.assertEqual(collision_energy_loss(elastic_collision(3, 5, 4, -2)).si_value, 0)

    def test_zero_mass_raises(self):
        with self.assertRaises(MechanicsError):
            elastic_collision(0, 1, 1, 1)

    def test_negative_mass_raises(self):
        with self.assertRaises(MechanicsError):
            elastic_collision(-1, 1, 1, 1)


class InelasticCollisionTest(unittest.TestCase):
    def test_common_final_velocity(self):
        result = inelastic_collision(2, 3, 5, -1)
        self.assertEqual(result.velocity_a_after.si_value, Fraction(7, 5))
        self.assertEqual(
            result.velocity_a_after.si_value, result.velocity_b_after.si_value
        )

    def test_momentum_conserved_independently(self):
        result = inelastic_collision(2, 3, 5, -1)
        before = total_momentum(2, 5, 3, -1)
        after = total_momentum(
            2, result.velocity_a_after.si_value, 3, result.velocity_b_after.si_value
        )
        self.assertEqual(before, after)

    def test_energy_is_lost(self):
        result = inelastic_collision(2, 3, 5, -1)
        self.assertGreater(collision_energy_loss(result).si_value, 0)

    def test_consistent(self):
        self.assertTrue(inelastic_collision(2, 3, 5, -1).is_consistent())

    def test_stationary_target(self):
        # (1*4 + 3*0) / (1 + 3) = 1 m/s
        result = inelastic_collision(1, 3, 4, 0)
        self.assertEqual(result.velocity_a_after.si_value, 1)


class CollisionTypeTest(unittest.TestCase):
    def test_requires_collision(self):
        with self.assertRaises(MechanicsError):
            collision_energy_loss("not a collision")

    def test_render_mentions_kind(self):
        self.assertIn("elastic", str(elastic_collision(1, 1, 1, 0)))
        self.assertIn("inelastic", str(inelastic_collision(1, 1, 1, 0)))

    def test_impossible_collision_is_inconsistent(self):
        # Momentum violated: constructed directly to prove is_consistent detects it.
        bad = Collision(
            mass_a=__import__("ultron_core.units", fromlist=["quantity"]).quantity(1, "kg"),
            mass_b=__import__("ultron_core.units", fromlist=["quantity"]).quantity(1, "kg"),
            velocity_a_before=__import__("ultron_core.units", fromlist=["quantity"]).quantity(1, "m/s"),
            velocity_b_before=__import__("ultron_core.units", fromlist=["quantity"]).quantity(1, "m/s"),
            velocity_a_after=__import__("ultron_core.units", fromlist=["quantity"]).quantity(5, "m/s"),
            velocity_b_after=__import__("ultron_core.units", fromlist=["quantity"]).quantity(5, "m/s"),
            elastic=False,
        )
        self.assertFalse(bad.is_consistent())


class ProjectileTest(unittest.TestCase):
    def setUp(self):
        self.result = projectile(3, 4, 10)

    def test_flight_time(self):
        self.assertEqual(self.result.flight_time.si_value, Fraction(4, 5))

    def test_range(self):
        self.assertEqual(self.result.range.si_value, Fraction(12, 5))

    def test_peak_height(self):
        self.assertEqual(self.result.peak_height.si_value, Fraction(4, 5))

    def test_apex_speed_is_horizontal(self):
        self.assertEqual(self.result.apex_speed().si_value, 3)

    def test_default_gravity(self):
        result = projectile(1, 1)
        self.assertEqual(result.flight_time.si_value, Fraction(2) / Fraction("9.81"))

    def test_downward_launch_rejected(self):
        with self.assertRaises(MechanicsError):
            projectile(3, -1, 10)

    def test_zero_gravity_rejected(self):
        with self.assertRaises(MechanicsError):
            projectile(3, 4, 0)

    def test_render(self):
        self.assertIn("range", str(self.result))


class SpringTest(unittest.TestCase):
    def test_returns_inexact_value(self):
        period = period_of_spring(1, 4)
        self.assertIsInstance(period, InexactValue)
        self.assertIn("2*pi", period.expression)

    def test_matches_half_period_of_pi(self):
        # 2*pi*sqrt(1/4) = pi
        self.assertAlmostEqual(period_of_spring(1, 4).as_float(), 3.14159265, places=6)

    def test_quadrupling_mass_doubles_period(self):
        one = period_of_spring(1, 1).as_float()
        four = period_of_spring(4, 1).as_float()
        self.assertAlmostEqual(four / one, 2, places=6)

    def test_wrong_stiffness_dimension(self):
        with self.assertRaises(MechanicsError):
            period_of_spring(1, (4, "J"))

    def test_zero_mass_rejected(self):
        with self.assertRaises(MechanicsError):
            period_of_spring(0, 4)

    def test_inexact_value_needs_expression(self):
        with self.assertRaises(MechanicsError):
            InexactValue("", Fraction(1))

    def test_inexact_value_rejects_float(self):
        with self.assertRaises(TypeError):
            InexactValue("sqrt(2)", 1.4142)


class ExactnessTest(unittest.TestCase):
    def test_no_floats_in_collision_results(self):
        result = elastic_collision(3, 5, 4, -2)
        self.assertIsInstance(result.velocity_a_after.si_value, Fraction)
        self.assertIsInstance(result.velocity_b_after.si_value, Fraction)

    def test_determinism(self):
        self.assertEqual(
            elastic_collision(3, 5, 4, -2).velocity_a_after.si_value,
            elastic_collision(3, 5, 4, -2).velocity_a_after.si_value,
        )

    def test_third_law_style_symmetry(self):
        # Swapping the bodies swaps the outcomes.
        forward = elastic_collision(2, 5, 3, -1)
        backward = elastic_collision(5, 2, -1, 3)
        self.assertEqual(
            forward.velocity_a_after.si_value, backward.velocity_b_after.si_value
        )


if __name__ == "__main__":
    unittest.main()
