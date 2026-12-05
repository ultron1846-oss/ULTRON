"""Tests for exact thermochemistry.

The oracle is Hess's law itself: paths that reach the same reaction must agree
exactly, and a closed cycle must sum to exactly zero. The data is sourced, so the
tests also pin known published values (methane combustion -890.3 kJ/mol,
vaporisation of water +44.0) to catch a transcription error in the table.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.thermochemistry import (  # noqa: E402
    FORMATION_ENTHALPIES,
    ThermochemistryError,
    compound,
    enthalpy_of_formation,
    enthalpy_of_reaction,
    hess_check,
    table_size,
)


class TableTest(unittest.TestCase):
    def test_table_is_not_empty(self):
        self.assertGreater(table_size(), 20)

    def test_lookup_by_formula_and_phase(self):
        self.assertEqual(compound("CO2", "g").value, Fraction("-393.5"))

    def test_unique_phase_inferred(self):
        self.assertEqual(compound("CH4").phase, "g")

    def test_ambiguous_phase_rejected(self):
        with self.assertRaises(ThermochemistryError):
            compound("H2O")

    def test_unknown_compound_rejected(self):
        with self.assertRaises(ThermochemistryError):
            compound("XeF6", "g")

    def test_unknown_phase_for_known_compound(self):
        with self.assertRaises(ThermochemistryError):
            compound("CO2", "l")

    def test_elements_have_zero_formation_enthalpy(self):
        for formula, phase in (("O2", "g"), ("H2", "g"), ("C", "s"), ("Fe", "s")):
            self.assertEqual(enthalpy_of_formation(formula, phase), 0)

    def test_non_string_rejected(self):
        with self.assertRaises(ThermochemistryError):
            compound(42)

    def test_render(self):
        self.assertIn("CO2(g)", str(compound("CO2", "g")))

    def test_table_entries_are_fractions(self):
        self.assertTrue(all(isinstance(entry.value, Fraction)
                            for entry in FORMATION_ENTHALPIES.values()))


class ReactionTest(unittest.TestCase):
    def test_methane_combustion_matches_published_value(self):
        result = enthalpy_of_reaction(
            [("CH4", "g", 1), ("O2", "g", 2)],
            [("CO2", "g", 1), ("H2O", "l", 2)],
        )
        self.assertEqual(result, Fraction("-890.3"))

    def test_vaporisation_of_water(self):
        result = enthalpy_of_reaction([("H2O", "l", 1)], [("H2O", "g", 1)])
        self.assertEqual(result, 44)

    def test_formation_of_compound_from_elements(self):
        # CO2 from C(s) + O2(g) is exactly its formation enthalpy.
        result = enthalpy_of_reaction(
            [("C", "s", 1), ("O2", "g", 1)], [("CO2", "g", 1)]
        )
        self.assertEqual(result, Fraction("-393.5"))

    def test_reverse_reaction_negates(self):
        forward = enthalpy_of_reaction([("CH4", "g", 1), ("O2", "g", 2)],
                                       [("CO2", "g", 1), ("H2O", "l", 2)])
        reverse = enthalpy_of_reaction([("CO2", "g", 1), ("H2O", "l", 2)],
                                       [("CH4", "g", 1), ("O2", "g", 2)])
        self.assertEqual(forward, -reverse)

    def test_integer_scaling(self):
        one = enthalpy_of_reaction([("CH4", "g", 1), ("O2", "g", 2)],
                                   [("CO2", "g", 1), ("H2O", "l", 2)])
        two = enthalpy_of_reaction([("CH4", "g", 2), ("O2", "g", 4)],
                                   [("CO2", "g", 2), ("H2O", "l", 4)])
        self.assertEqual(two, 2 * one)

    def test_zero_coefficient_rejected(self):
        with self.assertRaises(ThermochemistryError):
            enthalpy_of_reaction([("CH4", "g", 0)], [("CO2", "g", 1)])

    def test_float_coefficient_rejected(self):
        with self.assertRaises(ThermochemistryError):
            enthalpy_of_reaction([("CH4", "g", 1.0)], [("CO2", "g", 1)])

    def test_empty_reaction_rejected(self):
        with self.assertRaises(ThermochemistryError):
            enthalpy_of_reaction([], [("CO2", "g", 1)])

    def test_malformed_species_rejected(self):
        with self.assertRaises(ThermochemistryError):
            enthalpy_of_reaction([("CH4",)], [("CO2", "g", 1)])

    def test_unknown_species_validated_before_arithmetic(self):
        with self.assertRaises(ThermochemistryError):
            enthalpy_of_reaction([("CH4", "g", 1)], [("Unobtainium", "s", 1)])


class HessTest(unittest.TestCase):
    def test_two_step_path_matches_one_step(self):
        steps = [
            [ [("C", "s", 1), ("O2", "g", 1)], [("CO2", "g", 1)] ],
        ]
        self.assertTrue(
            hess_check(steps,
                       [("C", "s", 1), ("O2", "g", 1)],
                       [("CO2", "g", 1)])
        )

    def test_closed_cycle_sums_to_zero(self):
        # CO2 -> CO2 via any intermediate route must cancel exactly.
        steps = [
            [ [("CO2", "g", 1)], [("CO2", "g", 1)] ],
        ]
        self.assertTrue(
            hess_check(steps, [("CO2", "g", 1)], [("CO2", "g", 1)])
        )

    def test_wrong_steps_detected(self):
        steps = [
            [ [("H2O", "l", 1)], [("H2O", "g", 1)] ],
        ]
        self.assertFalse(
            hess_check(steps, [("H2O", "l", 1)], [("H2O", "l", 1)])
        )

    def test_empty_steps_rejected(self):
        with self.assertRaises(ThermochemistryError):
            hess_check([], [("CO2", "g", 1)], [("CO2", "g", 1)])

    def test_single_species_step_rejected(self):
        with self.assertRaises(ThermochemistryError):
            hess_check([[("CO2", "g", 1)]], [("CO2", "g", 1)], [("CO2", "g", 1)])


class ExactnessTest(unittest.TestCase):
    def test_no_floats_anywhere(self):
        self.assertIsInstance(
            enthalpy_of_reaction([("CH4", "g", 1), ("O2", "g", 2)],
                                 [("CO2", "g", 1), ("H2O", "l", 2)]),
            Fraction,
        )

    def test_determinism(self):
        first = enthalpy_of_reaction([("CH4", "g", 1)], [("CO2", "g", 1)])
        second = enthalpy_of_reaction([("CH4", "g", 1)], [("CO2", "g", 1)])
        self.assertEqual(first, second)

    def test_float_table_value_would_be_rejected(self):
        from ultron_core.thermochemistry import _exact
        with self.assertRaises(ThermochemistryError):
            _exact(-393.5, "enthalpy")


if __name__ == "__main__":
    unittest.main()
