"""Tests for exact stoichiometry.

The oracle here is deliberately different from the implementation: balancing is
found by linear algebra, so the tests check the *result* by counting atoms
formula-by-formula and by comparing total mass on each side. Two independent
routes to "the equation is balanced", or the test proves nothing.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.stoichiometry import (  # noqa: E402
    Equation,
    FormulaError,
    MassRange,
    ReactionError,
    UnknownElement,
    balance,
    element,
    elements,
    empirical_formula,
    formula_mass,
    limiting_reagent,
    molar_mass,
    molecular_formula,
    moles_from_mass,
    mass_from_moles,
    parse_composition,
    parse_equation,
    percent_composition,
    percent_yield,
    theoretical_yield,
)


def atom_tally(formulas_with_coefficients):
    """Independent atom counter: no shared code with the balancing solver."""
    tally = {}
    for formula, coefficient in formulas_with_coefficients:
        for symbol, count in parse_composition(formula).items():
            tally[symbol] = tally.get(symbol, 0) + count * coefficient
    return tally


class ElementTableTest(unittest.TestCase):
    def test_table_is_populated(self):
        self.assertGreater(len(elements()), 70)

    def test_lookup_by_symbol(self):
        self.assertEqual(element("Fe").symbol, "Fe")
        self.assertEqual(element("Fe").number, 26)

    def test_unknown_element_raises(self):
        with self.assertRaises(UnknownElement):
            element("Xx")

    def test_case_sensitive(self):
        with self.assertRaises(UnknownElement):
            element("FE")

    def test_elements_ordered_by_atomic_number(self):
        symbols = elements()
        numbers = [element(symbol).number for symbol in symbols]
        self.assertEqual(numbers, sorted(numbers))

    def test_interval_elements_are_marked(self):
        self.assertTrue(element("H").is_interval)
        self.assertTrue(element("O").is_interval)
        self.assertTrue(element("Cl").is_interval)

    def test_single_value_elements_are_not_intervals(self):
        self.assertFalse(element("Fe").is_interval)
        self.assertFalse(element("Au").is_interval)

    def test_conventional_is_midpoint(self):
        hydrogen = element("H")
        self.assertEqual(hydrogen.conventional, (hydrogen.low + hydrogen.high) / 2)

    def test_interval_bounds_are_ordered(self):
        for symbol in elements():
            weight = element(symbol)
            self.assertLessEqual(weight.low, weight.high)


class ParsingTest(unittest.TestCase):
    def test_simple_formula(self):
        self.assertEqual(parse_composition("H2O"), {"H": 2, "O": 1})

    def test_implicit_subscript_of_one(self):
        self.assertEqual(parse_composition("NaCl"), {"Na": 1, "Cl": 1})

    def test_nested_parentheses(self):
        self.assertEqual(parse_composition("Ca(OH)2"), {"Ca": 1, "O": 2, "H": 2})

    def test_deeply_nested(self):
        self.assertEqual(
            parse_composition("Al2(SO4)3"),
            {"Al": 2, "S": 3, "O": 12},
        )

    def test_parentheses_with_multiplier_and_suffix(self):
        composition = parse_composition("(NH4)2Cr2O7")
        self.assertEqual(composition, {"N": 2, "H": 8, "Cr": 2, "O": 7})

    def test_hydrate_dot(self):
        composition = parse_composition("CuSO4·5H2O")
        self.assertEqual(composition, {"Cu": 1, "S": 1, "O": 9, "H": 10})

    def test_hydrate_star(self):
        self.assertEqual(parse_composition("CuSO4*5H2O"), parse_composition("CuSO4·5H2O"))

    def test_single_element(self):
        self.assertEqual(parse_composition("Fe"), {"Fe": 1})

    def test_unknown_element_in_formula_raises(self):
        with self.assertRaises(UnknownElement):
            parse_composition("Zz2O")

    def test_empty_formula_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("")

    def test_unbalanced_parenthesis_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("Ca(OH2")

    def test_zero_subscript_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("H0O")

    def test_whitespace_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("H2 O")

    def test_charge_notation_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("SO4^2-")

    def test_non_string_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition(None)

    def test_dot_alone_raises(self):
        with self.assertRaises(FormulaError):
            parse_composition("H2O·")


class MolarMassTest(unittest.TestCase):
    def test_water_range_brackets_conventional(self):
        water = molar_mass("H2O")
        self.assertLess(water.low, water.high)
        # 2 * 1.00784 + 15.99903 and 2 * 1.00811 + 15.99977
        self.assertEqual(water.low, Fraction("1.00784") * 2 + Fraction("15.99903"))
        self.assertEqual(water.high, Fraction("1.00811") * 2 + Fraction("15.99977"))

    def test_single_valued_element_is_exact(self):
        gold = molar_mass("Au")
        self.assertEqual(gold.low, gold.high)
        self.assertEqual(gold.low, Fraction("196.966570"))

    def test_mass_of_formula_is_sum_of_parts(self):
        total = molar_mass("Fe2O3")
        parts = molar_mass("Fe") * 2 + molar_mass("O") * 3
        self.assertEqual(total.low, parts.low)
        self.assertEqual(total.high, parts.high)

    def test_formula_mass_alias(self):
        self.assertEqual(formula_mass("NaCl").low, molar_mass("NaCl").low)

    def test_percent_composition_brackets_100(self):
        parts = percent_composition("H2O")
        total_low = sum(part.low for part in parts.values())
        total_high = sum(part.high for part in parts.values())
        self.assertLessEqual(total_low, 100)
        self.assertGreaterEqual(total_high, 100)

    def test_percent_composition_oxygen_dominates_water(self):
        parts = percent_composition("H2O")
        self.assertGreater(parts["O"].low, parts["H"].high)

    def test_percent_composition_unknown_element(self):
        with self.assertRaises(UnknownElement):
            percent_composition("ZzO")

    def test_moles_from_mass_is_interval(self):
        moles = moles_from_mass("H2O", 18)
        self.assertEqual(moles.unit, "mol")
        self.assertAlmostEqual(float(moles.midpoint), 0.999, places=2)

    def test_moles_round_trip(self):
        moles = moles_from_mass("Fe", "55.845")
        back = mass_from_moles("Fe", moles.midpoint)
        self.assertAlmostEqual(float(back.midpoint), 55.845, places=9)

    def test_negative_mass_raises(self):
        with self.assertRaises(ValueError):
            moles_from_mass("H2O", -1)

    def test_float_mass_raises(self):
        with self.assertRaises(TypeError):
            moles_from_mass("H2O", 18.0)

    def test_float_moles_raises(self):
        with self.assertRaises(TypeError):
            mass_from_moles("H2O", 1.0)


class MassRangeTest(unittest.TestCase):
    def test_addition(self):
        total = MassRange(Fraction(1), Fraction(2)) + MassRange(Fraction(3), Fraction(4))
        self.assertEqual((total.low, total.high), (Fraction(4), Fraction(6)))

    def test_multiplication_scales_both_ends(self):
        scaled = MassRange(Fraction(1), Fraction(2)) * 3
        self.assertEqual((scaled.low, scaled.high), (Fraction(3), Fraction(6)))

    def test_division(self):
        divided = MassRange(Fraction(2), Fraction(4)) / 2
        self.assertEqual((divided.low, divided.high), (Fraction(1), Fraction(2)))

    def test_unit_mismatch_raises(self):
        with self.assertRaises(ValueError):
            MassRange(Fraction(1), Fraction(2), "g") + MassRange(Fraction(1), Fraction(2), "kg")

    def test_float_scale_raises(self):
        with self.assertRaises(TypeError):
            MassRange(Fraction(1), Fraction(2)) * 1.5

    def test_negative_scale_raises(self):
        with self.assertRaises(ValueError):
            MassRange(Fraction(1), Fraction(2)) * -1

    def test_inverted_bounds_raise(self):
        with self.assertRaises(ValueError):
            MassRange(Fraction(2), Fraction(1))

    def test_width(self):
        self.assertEqual(MassRange(Fraction(1), Fraction(3)).width, 2)

    def test_render_intervals(self):
        rendered = str(MassRange(Fraction(1), Fraction(2), "g/mol"))
        self.assertIn("..", rendered)
        self.assertIn("g/mol", rendered)

    def test_render_single_value(self):
        self.assertEqual(str(MassRange(Fraction(3, 2), Fraction(3, 2), "g")), "1.5 g")

    def test_rounded_is_tuple(self):
        low, high, unit = MassRange(Fraction(1), Fraction(2), "g").rounded(2)
        self.assertEqual((low, high, unit), (1.0, 2.0, "g"))


class BalanceTest(unittest.TestCase):
    def test_propane_combustion(self):
        equation = balance("C3H8 + O2 -> CO2 + H2O")
        self.assertEqual(equation.reactants, (("C3H8", 1), ("O2", 5)))
        self.assertEqual(equation.products, (("CO2", 3), ("H2O", 4)))

    def test_iron_oxide(self):
        equation = balance("Fe + O2 -> Fe2O3")
        self.assertEqual(equation.reactants, (("Fe", 4), ("O2", 3)))
        self.assertEqual(equation.products, (("Fe2O3", 2),))

    def test_water_synthesis(self):
        equation = balance("H2 + O2 -> H2O")
        self.assertEqual(equation.reactants, (("H2", 2), ("O2", 1)))

    def test_methane_combustion(self):
        equation = balance("CH4 + O2 -> CO2 + H2O")
        self.assertEqual(equation.reactants, (("CH4", 1), ("O2", 2)))
        self.assertEqual(equation.products, (("CO2", 1), ("H2O", 2)))

    def test_atoms_conserved_by_independent_tally(self):
        for text in (
            "C3H8 + O2 -> CO2 + H2O",
            "Fe + O2 -> Fe2O3",
            "Al + HCl -> AlCl3 + H2",
            "Na + Cl2 -> NaCl",
            "C6H12O6 + O2 -> CO2 + H2O",
        ):
            equation = balance(text)
            self.assertEqual(
                atom_tally(equation.reactants),
                atom_tally(equation.products),
                f"atoms differ for {text}",
            )

    def test_total_mass_conserved(self):
        equation = balance("C6H12O6 + O2 -> CO2 + H2O")
        left = sum(
            molar_mass(formula).midpoint * coefficient
            for formula, coefficient in equation.reactants
        )
        right = sum(
            molar_mass(formula).midpoint * coefficient
            for formula, coefficient in equation.products
        )
        self.assertEqual(left, right)

    def test_coefficients_have_no_common_factor(self):
        from math import gcd

        for text in ("C3H8 + O2 -> CO2 + H2O", "Fe + O2 -> Fe2O3", "H2 + O2 -> H2O"):
            equation = balance(text)
            common = 0
            for coefficient in equation.coefficients:
                common = gcd(common, coefficient)
            self.assertEqual(common, 1, f"{text} is not in lowest terms")

    def test_arrow_variants_are_equivalent(self):
        self.assertEqual(
            balance("H2 + O2 -> H2O").coefficients,
            balance("H2 + O2 = H2O").coefficients,
        )

    def test_missing_arrow_raises(self):
        with self.assertRaises(ReactionError):
            balance("H2 + O2")

    def test_empty_side_raises(self):
        with self.assertRaises(ReactionError):
            balance("H2 -> ")

    def test_unbalanceable_raises(self):
        with self.assertRaises(ReactionError):
            balance("H2 -> O2")

    def test_equation_str_renders_coefficients(self):
        self.assertEqual(str(balance("Fe + O2 -> Fe2O3")), "4Fe + 3O2 -> 2Fe2O3")

    def test_equation_str_omits_unit_coefficient(self):
        self.assertEqual(str(balance("H2 + O2 -> H2O")), "2H2 + O2 -> 2H2O")

    def test_equation_rejects_unbalanced_construction(self):
        with self.assertRaises(ReactionError):
            Equation(reactants=(("H2", 1),), products=(("H2O", 1),))

    def test_equation_rejects_zero_coefficient(self):
        with self.assertRaises(ReactionError):
            Equation(reactants=(("H2", 0),), products=(("H2", 0),))

    def test_coefficient_of(self):
        equation = balance("Fe + O2 -> Fe2O3")
        self.assertEqual(equation.coefficient_of("Fe2O3"), 2)

    def test_coefficient_of_absent_species_raises(self):
        with self.assertRaises(ReactionError):
            balance("Fe + O2 -> Fe2O3").coefficient_of("H2O")

    def test_side_of(self):
        equation = balance("Fe + O2 -> Fe2O3")
        self.assertEqual(equation.side_of("Fe"), "reactant")
        self.assertEqual(equation.side_of("Fe2O3"), "product")

    def test_parse_equation_returns_species(self):
        reactants, products = parse_equation("H2 + O2 -> H2O")
        self.assertEqual(reactants, ["H2", "O2"])
        self.assertEqual(products, ["H2O"])

    def test_parse_equation_rejects_phases(self):
        with self.assertRaises(ReactionError):
            parse_equation("H2(g) + O2(g) -> H2O(l)")

    def test_balance_accepts_species_lists(self):
        equation = balance((["H2", "O2"], ["H2O"]))
        self.assertEqual(equation.coefficients, (2, 1, 2))


class EmpiricalFormulaTest(unittest.TestCase):
    def test_glucose_percent_gives_ch2o(self):
        self.assertEqual(
            empirical_formula({"C": "40", "H": "6.71", "O": "53.29"}), "CH2O"
        )

    def test_water(self):
        self.assertEqual(empirical_formula({"H": "11.19", "O": "88.81"}), "H2O")

    def test_hydrocarbon(self):
        self.assertEqual(empirical_formula({"C": "92.26", "H": "7.74"}), "CH")

    def test_hill_order_puts_carbon_first(self):
        formula = empirical_formula({"H": "6.71", "O": "53.29", "C": "40"})
        self.assertTrue(formula.startswith("C"))

    def test_molecular_formula_scales(self):
        self.assertEqual(molecular_formula("CH2O", "180.16"), "C6H12O6")

    def test_molecular_formula_unit_multiple(self):
        self.assertEqual(molecular_formula("H2O", "18.02"), "H2O")

    def test_molecular_formula_rejects_non_integer_multiple(self):
        with self.assertRaises(ReactionError):
            molecular_formula("CH2O", "100")

    def test_molecular_formula_rejects_too_small(self):
        with self.assertRaises(ReactionError):
            molecular_formula("C6H12O6", "10")

    def test_empirical_rejects_empty(self):
        with self.assertRaises(FormulaError):
            empirical_formula({})

    def test_empirical_rejects_negative(self):
        with self.assertRaises(FormulaError):
            empirical_formula({"C": "-1"})

    def test_empirical_rejects_impossible_data(self):
        with self.assertRaises(FormulaError):
            empirical_formula({"Fe": "10", "Au": "90"}, tolerance="0.0001")


class LimitingReagentTest(unittest.TestCase):
    def setUp(self):
        self.equation = balance("C3H8 + O2 -> CO2 + H2O")

    def test_propane_limits(self):
        result = limiting_reagent(self.equation, {"C3H8": "1", "O2": "5"}, "CO2")
        self.assertEqual(result.limiting, "C3H8")
        self.assertEqual(result.product_moles, 3)
        self.assertEqual(result.leftover.get("O2", 0), 0)

    def test_oxygen_limits(self):
        result = limiting_reagent(self.equation, {"C3H8": "1", "O2": "2"}, "CO2")
        self.assertEqual(result.limiting, "O2")
        self.assertEqual(result.product_moles, Fraction(6, 5))
        self.assertEqual(result.leftover["C3H8"], Fraction(3, 5))

    def test_extent_is_minimum_ratio(self):
        result = limiting_reagent(self.equation, {"C3H8": "2", "O2": "20"}, "CO2")
        self.assertEqual(result.extent, 2)
        self.assertEqual(result.product_moles, 6)

    def test_water_as_product(self):
        result = limiting_reagent(self.equation, {"C3H8": "1", "O2": "10"}, "H2O")
        self.assertEqual(result.product_moles, 4)

    def test_missing_reactant_raises(self):
        with self.assertRaises(ReactionError):
            limiting_reagent(self.equation, {"C3H8": "1"}, "CO2")

    def test_product_must_be_product(self):
        with self.assertRaises(ReactionError):
            limiting_reagent(self.equation, {"C3H8": "1", "O2": "1"}, "C3H8")

    def test_unknown_amount_key_raises(self):
        with self.assertRaises(ReactionError):
            limiting_reagent(self.equation, {"C3H8": "1", "O2": "1", "H2O": "1"}, "CO2")

    def test_negative_amount_raises(self):
        with self.assertRaises(ReactionError):
            limiting_reagent(self.equation, {"C3H8": "-1", "O2": "1"}, "CO2")

    def test_float_amount_raises(self):
        with self.assertRaises(TypeError):
            limiting_reagent(self.equation, {"C3H8": 1.0, "O2": "1"}, "CO2")

    def test_theoretical_yield_matches(self):
        amount = theoretical_yield(self.equation, {"C3H8": "1", "O2": "5"}, "CO2")
        self.assertEqual(amount, 3)

    def test_accepts_equation_string(self):
        result = limiting_reagent("H2 + O2 -> H2O", {"H2": "4", "O2": "1"}, "H2O")
        self.assertEqual(result.limiting, "O2")
        self.assertEqual(result.product_moles, 2)


class YieldTest(unittest.TestCase):
    def test_percent_yield(self):
        self.assertEqual(percent_yield("3", "4"), 75)

    def test_percent_yield_exact_fraction(self):
        self.assertEqual(percent_yield("1", "3"), Fraction(100, 3))

    def test_zero_theoretical_raises(self):
        with self.assertRaises(ReactionError):
            percent_yield("1", "0")

    def test_negative_actual_raises(self):
        with self.assertRaises(ReactionError):
            percent_yield("-1", "4")

    def test_float_raises(self):
        with self.assertRaises(TypeError):
            percent_yield(3.0, "4")


class DeterminismTest(unittest.TestCase):
    def test_balancing_is_deterministic(self):
        first = balance("C3H8 + O2 -> CO2 + H2O")
        second = balance("C3H8 + O2 -> CO2 + H2O")
        self.assertEqual(first.coefficients, second.coefficients)

    def test_molar_mass_is_deterministic(self):
        self.assertEqual(molar_mass("Fe2O3").low, molar_mass("Fe2O3").low)

    def test_no_float_leaks_into_results(self):
        for value in (
            molar_mass("H2O").low,
            moles_from_mass("H2O", "18").midpoint,
            theoretical_yield("H2 + O2 -> H2O", {"H2": "4", "O2": "1"}, "H2O"),
        ):
            self.assertIsInstance(value, Fraction)


if __name__ == "__main__":
    unittest.main()
