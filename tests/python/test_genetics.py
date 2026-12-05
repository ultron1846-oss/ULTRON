"""Tests for exact Mendelian genetics.

The oracle is the textbook ratio, computed independently: a cross is checked by
summing its distribution to one, and by whether the phenotype collapse reproduces
3:1, 1:2:1, 1:1 and 9:3:3:1 - results that are derived from the model rather than
stored in it.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.genetics import (  # noqa: E402
    Cross,
    GeneticsError,
    PhenotypeRatios,
    allele_frequencies,
    chi_square_statistic,
    cross,
    dihybrid_cross,
    dominant_phenotype,
    gametes,
    hardy_weinberg,
    monohybrid_cross,
    punnett,
    testcross,
)


class GameteTest(unittest.TestCase):
    def test_homozygote_produces_one_gamete(self):
        self.assertEqual(gametes("AA"), {"A": Fraction(1, 1)})

    def test_heterozygote_splits_evenly(self):
        self.assertEqual(gametes("Aa"), {"A": Fraction(1, 2), "a": Fraction(1, 2)})

    def test_allele_order_does_not_matter(self):
        self.assertEqual(gametes("aA"), gametes("Aa"))

    def test_recessive_homozygote(self):
        self.assertEqual(gametes("aa"), {"a": Fraction(1, 1)})

    def test_bad_length(self):
        with self.assertRaises(GeneticsError):
            gametes("AAA")

    def test_non_letters(self):
        with self.assertRaises(GeneticsError):
            gametes("A1")

    def test_non_string(self):
        with self.assertRaises(GeneticsError):
            gametes(12)


class CrossTest(unittest.TestCase):
    def test_monohybrid_is_one_two_one(self):
        result = cross("Aa", "Aa")
        self.assertEqual(result.probability("AA"), Fraction(1, 4))
        self.assertEqual(result.probability("Aa"), Fraction(1, 2))
        self.assertEqual(result.probability("aa"), Fraction(1, 4))

    def test_ratio_is_lowest_integers(self):
        self.assertEqual(cross("Aa", "Aa").ratio(),
                         {"AA": 1, "Aa": 2, "aa": 1})

    def test_homozygote_by_homozygote(self):
        result = cross("AA", "AA")
        self.assertEqual(result.probability("AA"), 1)

    def test_homozygote_by_recessive_gives_all_heterozygotes(self):
        result = cross("AA", "aa")
        self.assertEqual(result.probability("Aa"), 1)

    def test_distribution_sums_to_one(self):
        for mother, father in (("AA", "Aa"), ("Aa", "aa"), ("aa", "aa"), ("Aa", "Aa")):
            total = sum(cross(mother, father).offspring.values(), Fraction(0))
            self.assertEqual(total, 1)

    def test_allele_order_is_canonical(self):
        self.assertEqual(cross("aA", "Aa").offspring, cross("Aa", "Aa").offspring)

    def test_unknown_genotype_has_zero_probability(self):
        self.assertEqual(cross("AA", "AA").probability("aa"), 0)

    def test_render(self):
        self.assertIn("Aa x Aa", str(cross("Aa", "Aa")))

    def test_punnett_alias(self):
        self.assertEqual(punnett("Aa", "Aa").offspring, cross("Aa", "Aa").offspring)

    def test_cross_rejects_non_unit_total(self):
        with self.assertRaises(GeneticsError):
            Cross(mother="Aa", father="Aa", offspring={"AA": Fraction(1, 2)})

    def test_monohybrid_helper(self):
        self.assertEqual(monohybrid_cross("A", "a").offspring, cross("Aa", "Aa").offspring)

    def test_testcross_helper_is_one_to_one(self):
        self.assertEqual(testcross("A", "a").ratio(), {"Aa": 1, "aa": 1})


class PhenotypeTest(unittest.TestCase):
    def test_monohybrid_gives_three_to_one(self):
        ratios = dominant_phenotype(cross("Aa", "Aa"), dominant_allele="A")
        self.assertEqual(ratios.simplified(), {"dominant": 3, "recessive": 1})

    def test_phenotype_probabilities(self):
        ratios = dominant_phenotype(cross("Aa", "Aa"), dominant_allele="A")
        self.assertEqual(ratios["dominant"], Fraction(3, 4))

    def test_backcross_gives_one_to_one(self):
        ratios = dominant_phenotype(cross("Aa", "aa"), dominant_allele="A")
        self.assertEqual(ratios.simplified(), {"dominant": 1, "recessive": 1})

    def test_homozygous_dominant_gives_all_dominant(self):
        ratios = dominant_phenotype(cross("AA", "aa"), dominant_allele="A")
        self.assertEqual(ratios["dominant"], 1)
        self.assertEqual(ratios["recessive"], 0)

    def test_custom_labels(self):
        ratios = dominant_phenotype(
            cross("Aa", "Aa"), dominant_allele="A",
            dominant_label="tall", recessive_label="short",
        )
        self.assertEqual(ratios.simplified(), {"tall": 3, "short": 1})

    def test_requires_cross(self):
        with self.assertRaises(GeneticsError):
            dominant_phenotype("Aa x Aa", dominant_allele="A")

    def test_ratios_must_sum_to_one(self):
        with self.assertRaises(GeneticsError):
            PhenotypeRatios(phenotypes={"dominant": Fraction(1, 2)})

    def test_render(self):
        self.assertIn("dominant", str(dominant_phenotype(cross("Aa", "Aa"),
                                                         dominant_allele="A")))


class DihybridTest(unittest.TestCase):
    def setUp(self):
        self.combined = dihybrid_cross(("A", "a"), ("B", "b"))

    def test_sums_to_one(self):
        self.assertEqual(sum(self.combined.values(), Fraction(0)), 1)

    def test_nine_genotype_classes(self):
        self.assertEqual(len(self.combined), 9)

    def test_phenotype_classes_are_nine_three_three_one(self):
        classes: dict[str, Fraction] = {}
        for key, probability in self.combined.items():
            first, second = key.split(":")
            label = ("A" if "A" in first else "a") + ("B" if "B" in second else "b")
            classes[label] = classes.get(label, Fraction(0)) + probability
        self.assertEqual(
            {label: classes[label] for label in sorted(classes)},
            {
                "Ab": Fraction(3, 16),
                "AB": Fraction(9, 16),
                "aB": Fraction(3, 16),
                "ab": Fraction(1, 16),
            },
        )

    def test_independence_is_the_product_of_single_locus_crosses(self):
        single = cross("Aa", "Aa")
        # Marginalising the joint over the second locus must recover the first.
        first_marginal: dict[str, Fraction] = {}
        for key, probability in self.combined.items():
            first = key.split(":")[0]
            first_marginal[first] = first_marginal.get(first, Fraction(0)) + probability
        self.assertEqual(first_marginal, dict(single.offspring))

    def test_joint_is_the_product_of_marginals(self):
        # The two loci use different allele letters, so each has its own cross.
        first_locus = cross("Aa", "Aa")
        second_locus = cross("Bb", "Bb")
        for key, probability in self.combined.items():
            first, second = key.split(":")
            self.assertEqual(
                probability,
                first_locus.offspring[first] * second_locus.offspring[second],
            )


class HardyWeinbergTest(unittest.TestCase):
    def test_equal_alleles(self):
        self.assertEqual(
            hardy_weinberg({"A": "1/2", "a": "1/2"}),
            {"AA": Fraction(1, 4), "Aa": Fraction(1, 2), "aa": Fraction(1, 4)},
        )

    def test_frequencies_sum_to_one(self):
        for p in (Fraction(1, 10), Fraction(1, 3), Fraction(9, 10)):
            frequencies = hardy_weinberg({"A": p, "a": 1 - p})
            self.assertEqual(sum(frequencies.values(), Fraction(0)), 1)

    def test_square_expansion(self):
        p = Fraction(3, 5)
        q = 1 - p
        frequencies = hardy_weinberg({"A": p, "a": q})
        self.assertEqual(frequencies["AA"], p * p)
        self.assertEqual(frequencies["Aa"], 2 * p * q)
        self.assertEqual(frequencies["aa"], q * q)

    def test_must_sum_to_one(self):
        with self.assertRaises(GeneticsError):
            hardy_weinberg({"A": "1/2", "a": "1/3"})

    def test_two_alleles_only(self):
        with self.assertRaises(GeneticsError):
            hardy_weinberg({"A": "1/3", "a": "1/3", "b": "1/3"})

    def test_negative_frequency(self):
        with self.assertRaises(GeneticsError):
            hardy_weinberg({"A": "3/2", "a": "-1/2"})

    def test_float_rejected(self):
        with self.assertRaises(GeneticsError):
            hardy_weinberg({"A": 0.5, "a": "1/2"})


class AlleleFrequencyTest(unittest.TestCase):
    def test_counts(self):
        frequencies = allele_frequencies({"AA": 50, "Aa": 30, "aa": 20})
        self.assertEqual(frequencies, {"A": Fraction(13, 20), "a": Fraction(7, 20)})

    def test_frequencies_sum_to_one(self):
        frequencies = allele_frequencies({"AA": 3, "Aa": 7, "aa": 2})
        self.assertEqual(sum(frequencies.values(), Fraction(0)), 1)

    def test_all_homozygous(self):
        self.assertEqual(allele_frequencies({"AA": 4}), {"A": Fraction(1)})

    def test_zero_total_rejected(self):
        with self.assertRaises(GeneticsError):
            allele_frequencies({"AA": 0, "aa": 0})

    def test_negative_count_rejected(self):
        with self.assertRaises(GeneticsError):
            allele_frequencies({"AA": -1, "aa": 2})

    def test_float_count_rejected(self):
        with self.assertRaises(GeneticsError):
            allele_frequencies({"AA": 1.5})

    def test_empty_rejected(self):
        with self.assertRaises(GeneticsError):
            allele_frequencies({})


class ChiSquareTest(unittest.TestCase):
    def test_perfect_fit_is_zero(self):
        self.assertEqual(chi_square_statistic([300, 100], [300, 100]), 0)

    def test_classic_monohybrid_deviation(self):
        # 3:1 expected from 400 offspring is 300:100; observed 290:110 gives
        # (10^2)/300 + (10^2)/100 = 1/3 + 1 = 4/3.
        self.assertEqual(
            chi_square_statistic([290, 110], [300, 100]), Fraction(4, 3)
        )

    def test_fractional_expected_counts(self):
        self.assertEqual(
            chi_square_statistic([9, 3, 3, 1], [Fraction(9, 1), 3, 3, 1]), 0
        )

    def test_length_mismatch(self):
        with self.assertRaises(GeneticsError):
            chi_square_statistic([1, 2], [1])

    def test_zero_expected_rejected(self):
        with self.assertRaises(GeneticsError):
            chi_square_statistic([1], [0])

    def test_float_observed_rejected(self):
        with self.assertRaises(GeneticsError):
            chi_square_statistic([1.5], [1])

    def test_empty_rejected(self):
        with self.assertRaises(GeneticsError):
            chi_square_statistic([], [])


class PropertyTest(unittest.TestCase):
    def test_every_two_allele_cross_sums_to_one(self):
        alleles = ("A", "a")
        genotypes = [first + second for first in alleles for second in alleles]
        for mother in genotypes:
            for father in genotypes:
                total = sum(cross(mother, father).offspring.values(), Fraction(0))
                self.assertEqual(total, 1, f"{mother} x {father}")

    def test_no_floats_in_results(self):
        result = cross("Aa", "Aa")
        self.assertTrue(all(isinstance(value, Fraction) for value in result.offspring.values()))
        self.assertIsInstance(hardy_weinberg({"A": "1/2", "a": "1/2"})["AA"], Fraction)

    def test_determinism(self):
        self.assertEqual(cross("Aa", "Aa").offspring, cross("Aa", "Aa").offspring)

    def test_symmetry_of_cross(self):
        self.assertEqual(cross("Aa", "aa").offspring, cross("aa", "Aa").offspring)


if __name__ == "__main__":
    unittest.main()
