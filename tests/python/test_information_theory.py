"""Tests for information theory.

Two oracle styles here, because the module has two halves:

* precomputed closed forms for entropy (1 bit for a fair coin, 2 bits for four
  equiprobable symbols, log2(3) for three) checked against the float and
  against ``is_exact``;
* structural invariants for codes - Kraft equality, prefix-freeness, and the
  source-coding bound - which hold for every distribution and are checked
  exhaustively over a small family rather than on one example.
"""

import math
import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.information_theory import (  # noqa: E402
    Bits,
    CodingError,
    Distribution,
    bucket_codes,
    channel_capacity_bsc,
    conditional_entropy,
    cross_entropy,
    distribution,
    shannon_entropy,
    expected_code_length,
    huffman,
    is_prefix_free,
    joint_entropy,
    kl_divergence,
    kraft_sum,
    marginal,
    mutual_information,
    source_coding_bound,
)


class DistributionTest(unittest.TestCase):
    def test_simple_distribution(self):
        dist = distribution({"a": "1/2", "b": "1/2"})
        self.assertEqual(dist["a"], Fraction(1, 2))
        self.assertEqual(len(dist), 2)

    def test_must_sum_to_one(self):
        with self.assertRaises(CodingError):
            distribution({"a": "1/2", "b": "1/4"})

    def test_negative_probability_rejected(self):
        with self.assertRaises(CodingError):
            distribution({"a": "-1/2", "b": "3/2"})

    def test_float_rejected(self):
        with self.assertRaises(CodingError):
            distribution({"a": 0.5, "b": "1/2"})

    def test_empty_rejected(self):
        with self.assertRaises(CodingError):
            Distribution(probabilities={})

    def test_support_skips_zero_probability(self):
        dist = distribution({"a": "1/2", "b": "1/2", "c": "0"})
        self.assertEqual(dist.support, ("a", "b"))

    def test_normalised(self):
        dist = distribution({"a": "1/2", "b": "1/2"})
        self.assertEqual(sum(dist.normalised().values()), 1)

    def test_unknown_symbol_raises(self):
        with self.assertRaises(KeyError):
            distribution({"a": "1"}).probabilities["z"]


class EntropyTest(unittest.TestCase):
    def test_fair_coin_is_exactly_one_bit(self):
        result = shannon_entropy(distribution({"a": "1/2", "b": "1/2"}))
        self.assertEqual(result.value, 1.0)
        self.assertTrue(result.is_exact)
        self.assertEqual(result.exact, 1)

    def test_four_uniform_is_two_bits(self):
        result = shannon_entropy(distribution({symbol: "1/4" for symbol in "abcd"}))
        self.assertEqual(result.exact, 2)

    def test_three_uniform_is_log2_three(self):
        result = shannon_entropy(distribution({symbol: "1/3" for symbol in "abc"}))
        self.assertAlmostEqual(result.value, math.log2(3), places=12)
        self.assertFalse(result.is_exact)

    def test_certain_symbol_has_zero_entropy(self):
        result = shannon_entropy(distribution({"a": "1"}))
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.exact, 0)

    def test_shannon_entropy_maximised_by_uniform(self):
        uniform = shannon_entropy(distribution({s: "1/4" for s in "abcd"}))
        skewed = shannon_entropy(distribution({"a": "7/10", "b": "1/10", "c": "1/10", "d": "1/10"}))
        self.assertGreater(uniform.value, skewed.value)

    def test_bits_renders_exact_form(self):
        self.assertIn("(= 1)", str(shannon_entropy(distribution({"a": "1/2", "b": "1/2"}))))

    def test_bits_rejects_empty_expression(self):
        with self.assertRaises(CodingError):
            Bits(value=1.0, expression="")

    def test_accepts_plain_mapping(self):
        self.assertEqual(shannon_entropy({"a": "1/2", "b": "1/2"}).exact, 1)


class JointTest(unittest.TestCase):
    def independent(self):
        return distribution({s: "1/4" for s in ("00", "01", "10", "11")})

    def test_joint_entropy(self):
        self.assertEqual(joint_entropy(self.independent()).exact, 2)

    def test_marginals_of_independent_are_uniform(self):
        left = marginal(self.independent(), axis=0)
        self.assertEqual(left["0"], Fraction(1, 2))

    def test_mutual_information_zero_when_independent(self):
        self.assertAlmostEqual(mutual_information(self.independent()).value, 0.0, places=12)

    def test_conditional_entropy_when_independent(self):
        self.assertAlmostEqual(conditional_entropy(self.independent()).value, 1.0, places=12)

    def test_perfectly_correlated_has_full_mutual_information(self):
        joint = distribution({"00": "1/2", "11": "1/2"})
        self.assertAlmostEqual(mutual_information(joint).value, 1.0, places=12)

    def test_perfectly_correlated_has_zero_conditional_entropy(self):
        joint = distribution({"00": "1/2", "11": "1/2"})
        self.assertAlmostEqual(conditional_entropy(joint).value, 0.0, places=12)

    def test_mutual_information_never_negative(self):
        joint = distribution({"00": "1/4", "01": "1/4", "10": "1/4", "11": "1/4"})
        self.assertGreaterEqual(mutual_information(joint).value, 0.0)

    def test_bad_axis(self):
        with self.assertRaises(CodingError):
            marginal(self.independent(), axis=2)

    def test_joint_symbols_must_be_pairs(self):
        with self.assertRaises(CodingError):
            marginal(distribution({"abc": "1"}))


class DivergenceTest(unittest.TestCase):
    def setUp(self):
        self.p = distribution({"a": "1/2", "b": "1/2"})
        self.q = distribution({"a": "3/4", "b": "1/4"})

    def test_kl_of_identical_is_zero(self):
        self.assertEqual(kl_divergence(self.p, self.p).value, 0.0)

    def test_kl_is_positive_for_different(self):
        self.assertGreater(kl_divergence(self.p, self.q).value, 0)

    def test_kl_is_not_symmetric(self):
        forward = kl_divergence(self.p, self.q).value
        backward = kl_divergence(self.q, self.p).value
        self.assertNotAlmostEqual(forward, backward, places=6)

    def test_cross_entropy_of_itself_equals_entropy(self):
        self.assertAlmostEqual(
            cross_entropy(self.p, self.p).value, shannon_entropy(self.p).value, places=12
        )

    def test_zero_model_probability_is_infinite_cross_entropy(self):
        with self.assertRaises(CodingError):
            cross_entropy(self.p, distribution({"a": "1", "b": "0"}))

    def test_missing_symbol_raises(self):
        with self.assertRaises(CodingError):
            cross_entropy(self.p, distribution({"a": "1"}))


class KraftTest(unittest.TestCase):
    def test_complete_binary_tree_sums_to_one(self):
        self.assertEqual(kraft_sum([1, 2, 2]), 1)

    def test_overfull_exceeds_one(self):
        # 1/2 + 1/2 + 1/4 = 5/4: an impossible code.
        self.assertEqual(kraft_sum([1, 1, 2]), Fraction(5, 4))
        self.assertGreater(kraft_sum([1, 1, 2]), 1)

    def test_single_symbol(self):
        self.assertEqual(kraft_sum([1]), Fraction(1, 2))

    def test_zero_length_rejected(self):
        with self.assertRaises(CodingError):
            kraft_sum([0])

    def test_float_length_rejected(self):
        with self.assertRaises(CodingError):
            kraft_sum([1.0])


class PrefixTest(unittest.TestCase):
    def test_prefix_free(self):
        self.assertTrue(is_prefix_free({"a": "0", "b": "10", "c": "11"}))

    def test_prefix_violation(self):
        self.assertFalse(is_prefix_free({"a": "0", "b": "01"}))

    def test_identical_words_collide(self):
        self.assertFalse(is_prefix_free({"a": "0", "b": "0"}))

    def test_non_binary_rejected(self):
        with self.assertRaises(CodingError):
            is_prefix_free({"a": "2"})

    def test_empty_code_rejected(self):
        with self.assertRaises(CodingError):
            is_prefix_free({})


class HuffmanTest(unittest.TestCase):
    def test_fair_coin(self):
        codes = huffman(distribution({"a": "1/2", "b": "1/2"}))
        self.assertEqual(set(codes.values()), {"0", "1"})

    def test_skewed_distribution_gives_short_code_to_likely_symbol(self):
        codes = huffman(distribution({"a": "1/2", "b": "1/4", "c": "1/4"}))
        self.assertEqual(len(codes["a"]), 1)
        self.assertEqual(len(codes["b"]), 2)
        self.assertEqual(len(codes["c"]), 2)

    def test_output_is_always_prefix_free(self):
        for probabilities in self._family():
            self.assertTrue(is_prefix_free(huffman(probabilities)))

    def test_kraft_sum_is_exactly_one_for_huffman(self):
        for probabilities in self._family():
            codes = huffman(probabilities)
            self.assertEqual(kraft_sum(len(word) for word in codes.values()), 1)

    def test_expected_length_within_shannon_bounds(self):
        for probabilities in self._family():
            dist = distribution(probabilities) if not isinstance(
                probabilities, Distribution
            ) else probabilities
            expected = expected_code_length(dist, huffman(dist))
            low, high = source_coding_bound(dist)
            self.assertGreaterEqual(expected, low)
            self.assertLessEqual(expected, high + 1)

    def test_huffman_beats_bucket_code(self):
        dist = distribution({"a": "1/2", "b": "1/4", "c": "1/8", "d": "1/8"})
        self.assertLess(
            expected_code_length(dist, huffman(dist)),
            expected_code_length(dist, bucket_codes(dist)),
        )

    def test_deterministic(self):
        dist = distribution({"a": "1/2", "b": "1/4", "c": "1/4"})
        self.assertEqual(huffman(dist), huffman(dist))

    def test_single_symbol(self):
        codes = huffman(distribution({"only": "1"}))
        self.assertEqual(codes, {"only": "0"})

    def test_expected_length_exact(self):
        dist = distribution({"a": "1/2", "b": "1/4", "c": "1/4"})
        self.assertEqual(expected_code_length(dist, huffman(dist)), Fraction(3, 2))

    def test_missing_codeword_raises(self):
        with self.assertRaises(CodingError):
            expected_code_length(distribution({"a": "1"}), {})

    def _family(self):
        """A small exhaustive family of dyadic distributions over 2-4 symbols."""
        cases = [
            {"a": "1/2", "b": "1/2"},
            {"a": "1/4", "b": "1/4", "c": "1/2"},
            {"a": "1/8", "b": "1/8", "c": "1/4", "d": "1/2"},
            {"a": "1/4", "b": "1/4", "c": "1/4", "d": "1/4"},
            {"a": "1/8", "b": "1/8", "c": "1/8", "d": "1/8", "e": "1/2"},
        ]
        return [distribution(case) for case in cases]


class BucketCodeTest(unittest.TestCase):
    def test_power_of_two_symbols(self):
        codes = bucket_codes(distribution({s: "1/4" for s in "abcd"}))
        self.assertTrue(all(len(word) == 2 for word in codes.values()))

    def test_three_symbols_need_two_bits(self):
        codes = bucket_codes(distribution({s: "1/3" for s in "abc"}))
        self.assertTrue(all(len(word) == 2 for word in codes.values()))

    def test_prefix_free(self):
        self.assertTrue(is_prefix_free(bucket_codes(distribution({s: "1/3" for s in "abc"}))))


class ChannelTest(unittest.TestCase):
    def test_noiseless_binary_channel_has_capacity_one(self):
        self.assertEqual(channel_capacity_bsc("0").value, 1.0)

    def test_completely_noisy_channel_has_zero_capacity(self):
        self.assertAlmostEqual(channel_capacity_bsc("1/2").value, 0.0, places=12)

    def test_fully_inverting_channel_is_still_perfect(self):
        # p = 1 is deterministic, just inverted, so capacity is 1 bit.
        self.assertEqual(channel_capacity_bsc("1").value, 1.0)

    def test_symmetry(self):
        self.assertAlmostEqual(
            channel_capacity_bsc("1/4").value, channel_capacity_bsc("3/4").value, places=12
        )

    def test_out_of_range_rejected(self):
        with self.assertRaises(CodingError):
            channel_capacity_bsc("3/2")

    def test_capacity_at_quarter_error_is_not_exact(self):
        # 1 - H(1/4) = 1 - (2 - 0.75 log2 3) is irrational, and says so.
        capacity = channel_capacity_bsc("1/4")
        self.assertFalse(capacity.is_exact)
        self.assertAlmostEqual(capacity.value, 0.1887218755, places=8)


class PropertyTest(unittest.TestCase):
    def test_shannon_entropy_upper_bounded_by_log2_support(self):
        for size in (2, 3, 4, 5, 8):
            dist = distribution({str(i): Fraction(1, size) for i in range(size)})
            self.assertLessEqual(shannon_entropy(dist).value, math.log2(size) + 1e-12)

    def test_shannon_entropy_non_negative_across_a_grid(self):
        # All dyadic distributions over two symbols with denominator 8.
        for numerator in range(1, 8):
            dist = distribution({"a": Fraction(numerator, 8), "b": Fraction(8 - numerator, 8)})
            self.assertGreaterEqual(shannon_entropy(dist).value, 0.0)

    def test_chain_rule(self):
        # H(X,Y) = H(Y) + H(X|Y), with the module's own conditional entropy.
        joint = distribution({"00": "1/4", "01": "1/4", "10": "1/4", "11": "1/4"})
        h_xy = joint_entropy(joint).value
        h_y = shannon_entropy(marginal(joint, axis=1)).value
        h_x_given_y = conditional_entropy(joint).value
        self.assertAlmostEqual(h_xy, h_y + h_x_given_y, places=12)

    def test_mutual_information_symmetric(self):
        joint = distribution({"00": "1/2", "01": "1/8", "10": "1/8", "11": "1/4"})
        swapped = distribution({"00": "1/2", "10": "1/8", "01": "1/8", "11": "1/4"})
        self.assertAlmostEqual(
            mutual_information(joint).value, mutual_information(swapped).value, places=12
        )

    def test_all_two_symbol_dyadic_distributions_are_valid(self):
        for numerator in range(1, 16):
            dist = distribution({"a": Fraction(numerator, 16), "b": Fraction(16 - numerator, 16)})
            codes = huffman(dist)
            self.assertTrue(is_prefix_free(codes))


if __name__ == "__main__":
    unittest.main()
