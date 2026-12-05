"""Tests for nuclear physics.

Oracles: the published D-T fusion Q-value (17.6 MeV), the binding energy per
nucleon of helium-4 (7.07 MeV), and the exactness of whole half-lives.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.nuclear import (  # noqa: E402
    DecayChain,
    NuclearError,
    activity,
    binding_energy_mev,
    decay_constant,
    energy_per_nucleon_mev,
    half_life_from_decay_constant,
    mass_energy_joules,
    mass_energy_mev,
    mean_life,
    nuclear_radius_fermi,
    q_value_mev,
    remaining_amount,
    remaining_fraction,
    u_to_kg,
)


class HalfLifeTest(unittest.TestCase):
    def test_whole_halvings_are_exact(self):
        self.assertEqual(remaining_fraction(1), Fraction(1, 2))
        self.assertEqual(remaining_fraction(3), Fraction(1, 8))
        self.assertEqual(remaining_fraction(10), Fraction(1, 1024))

    def test_zero_halvings_leave_everything(self):
        self.assertEqual(remaining_fraction(0), 1)

    def test_remaining_amount(self):
        self.assertEqual(remaining_amount(100, 3), Fraction(25, 2))

    def test_negative_halvings_rejected(self):
        with self.assertRaises(NuclearError):
            remaining_fraction(-1)

    def test_more_halvings_mean_less_left(self):
        for n in range(8):
            self.assertGreater(remaining_fraction(n), remaining_fraction(n + 1))

    def test_halvings_sum(self):
        # Two stages of 2 and 3 half-lives equal one stage of 5.
        self.assertEqual(remaining_fraction(2) * remaining_fraction(3), remaining_fraction(5))

    def test_decay_constant_of_carbon14(self):
        half_life = Fraction(5730) * 31557600
        self.assertAlmostEqual(decay_constant(half_life).as_float(), 3.8332e-12, places=15)

    def test_decay_constant_and_half_life_invert(self):
        half_life = Fraction(1000)
        lam = decay_constant(half_life).as_float()
        self.assertAlmostEqual(half_life_from_decay_constant(Fraction(lam)).as_float() / 1000, 1.0, places=9)

    def test_mean_life_exceeds_half_life(self):
        self.assertGreater(mean_life(10).as_float(), 10)

    def test_activity_decays(self):
        self.assertLess(activity(100, 10, 20).as_float(), activity(100, 10, 10).as_float())

    def test_zero_half_life_rejected(self):
        with self.assertRaises(NuclearError):
            decay_constant(0)


class EnergyTest(unittest.TestCase):
    def test_mass_energy_of_one_gram(self):
        self.assertAlmostEqual(float(mass_energy_joules(Fraction(1, 1000))) / 1e13, 8.9876, places=3)

    def test_mass_energy_mev_of_one_atomic_mass_unit(self):
        self.assertAlmostEqual(float(mass_energy_mev(u_to_kg(1))), 931.494, places=2)

    def test_binding_energy_matches_mass_energy(self):
        defect = Fraction(1, 10 ** 30)
        self.assertEqual(binding_energy_mev(defect), mass_energy_mev(defect))

    def test_helium_four_binding_per_nucleon(self):
        # Mass defect of He-4 is about 0.030377 u.
        per_nucleon = energy_per_nucleon_mev(u_to_kg("0.030377"), 4)
        self.assertAlmostEqual(float(per_nucleon), 7.074, places=2)

    def test_zero_nucleons_rejected(self):
        with self.assertRaises(NuclearError):
            energy_per_nucleon_mev(Fraction(1), 0)

    def test_deuterium_tritium_q_value(self):
        reactants = [u_to_kg("2.014102"), u_to_kg("3.016049")]
        products = [u_to_kg("4.002603"), u_to_kg("1.008665")]
        self.assertAlmostEqual(float(q_value_mev(reactants, products)), 17.59, places=1)

    def test_endothermic_reaction_has_negative_q(self):
        # Products heavier than reactants: energy must be supplied.
        q = q_value_mev([u_to_kg(2)], [u_to_kg(3)])
        self.assertLess(q, 0)

    def test_missing_side_rejected(self):
        with self.assertRaises(NuclearError):
            q_value_mev([], [u_to_kg(1)])


class RadiusTest(unittest.TestCase):
    def test_radius_scales_with_cube_root(self):
        small = nuclear_radius_fermi(8).as_float()
        large = nuclear_radius_fermi(64).as_float()
        self.assertAlmostEqual(large / small, 2.0, places=6)

    def test_radius_of_64_is_about_4_8_fm(self):
        self.assertAlmostEqual(nuclear_radius_fermi(64).as_float(), 4.8, places=1)


class ChainTest(unittest.TestCase):
    def test_stages_multiply_to_the_total(self):
        chain = DecayChain(initial_amount=Fraction(1000), steps=(1, 2))
        self.assertTrue(chain.verified())
        self.assertEqual(chain.final_amount(), 125)
        self.assertEqual(chain.total_halvings(), 3)

    def test_stage_amounts(self):
        chain = DecayChain(initial_amount=Fraction(1000), steps=(1, 2))
        self.assertEqual(chain.stage_amounts(), (Fraction(500), Fraction(125)))

    def test_empty_chain_rejected(self):
        with self.assertRaises(NuclearError):
            DecayChain(initial_amount=Fraction(1), steps=())

    def test_negative_step_rejected(self):
        with self.assertRaises(NuclearError):
            DecayChain(initial_amount=Fraction(1), steps=(-1,))


class ExactnessTest(unittest.TestCase):
    def test_exact_results_are_fractions(self):
        for value in (remaining_fraction(4), remaining_amount(10, 2),
                      mass_energy_joules(1), q_value_mev([1], [Fraction(1, 2)])):
            self.assertIsInstance(value, Fraction)

    def test_float_rejected(self):
        with self.assertRaises(NuclearError):
            mass_energy_joules(1.0)


if __name__ == "__main__":
    unittest.main()
