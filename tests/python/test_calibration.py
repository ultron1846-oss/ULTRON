"""Calibration arithmetic, checked against cases whose answer is known by hand.

Every number these helpers produce is small (an error of a few hundredths), so a sign error
or an off-by-one bin boundary is invisible in the aggregate. The tests pin the arithmetic
before any model is involved.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.calibration import (  # noqa: E402
    CalibrationError,
    auroc,
    brier_score,
    confidence,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    populated_bins,
    reliability,
)


class ConfidenceTests(unittest.TestCase):
    def test_no_scaling_is_the_geometric_mean_of_the_token_probabilities(self):
        # Two tokens at 0.81 and 0.25: the answer's probability is 0.2025.
        self.assertAlmostEqual(confidence(math.log(0.81) + math.log(0.25), 1.0), 0.2025)

    def test_a_temperature_above_one_softens_a_confident_answer(self):
        self.assertGreater(confidence(math.log(0.9), 4.0), confidence(math.log(0.9), 1.0))

    def test_a_temperature_below_one_sharpens_it(self):
        self.assertLess(confidence(math.log(0.5), 0.5), confidence(math.log(0.5), 1.0))

    def test_a_non_positive_temperature_is_refused(self):
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(CalibrationError):
                confidence(math.log(0.5), bad)


class ReliabilityTests(unittest.TestCase):
    def test_a_perfectly_calibrated_pile_has_zero_error(self):
        # Ten questions at 0.7 confidence, seven right: the bin's accuracy matches.
        table = reliability([0.7] * 10, [1] * 7 + [0] * 3)
        self.assertAlmostEqual(expected_calibration_error([0.7] * 10, [1] * 7 + [0] * 3), 0.0)
        self.assertEqual(table[7].count, 10)

    def test_overconfidence_is_the_gap_between_confidence_and_accuracy(self):
        # Confidence 0.9, accuracy 0.5: the error is 0.4, weighted by all ten questions.
        ece = expected_calibration_error([0.9] * 10, [1] * 5 + [0] * 5)
        self.assertAlmostEqual(ece, 0.4)

    def test_bins_are_weighted_by_their_population(self):
        # Nine questions at 0.1 (all wrong) and one at 0.9 (right): 0.1*9/10 + 0.1*1/10.
        confidences = [0.1] * 9 + [0.9]
        outcomes = [0] * 9 + [1]
        self.assertAlmostEqual(expected_calibration_error(confidences, outcomes), 0.1)

    def test_confidence_one_lands_in_the_last_bin_not_outside_it(self):
        table = reliability([1.0] * 4, [1] * 4)
        self.assertEqual(sum(bin.count for bin in table), 4)
        self.assertEqual(table[-1].count, 4)

    def test_an_empty_bin_reports_zero_rather_than_dividing_by_it(self):
        table = reliability([0.05, 0.95], [0, 1])
        self.assertIn(0, [bin.count for bin in table])
        self.assertEqual(populated_bins(table), 2)

    def test_lengths_must_match(self):
        with self.assertRaises(CalibrationError):
            expected_calibration_error([0.5, 0.6], [1])

    def test_outcomes_must_be_binary(self):
        with self.assertRaises(CalibrationError):
            expected_calibration_error([0.5], [2])

    def test_confidences_must_be_probabilities(self):
        for bad in (-0.1, 1.1):
            with self.assertRaises(CalibrationError):
                expected_calibration_error([bad], [1])

    def test_nothing_to_measure_is_refused(self):
        with self.assertRaises(CalibrationError):
            expected_calibration_error([], [])

    def test_brier_score_is_squared_error(self):
        self.assertAlmostEqual(brier_score([0.9, 0.1], [1, 0]), 0.01)


class DiscriminationTests(unittest.TestCase):
    def test_a_confidence_that_ranks_right_answers_first_scores_one(self):
        self.assertAlmostEqual(auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)

    def test_a_confidence_that_ranks_them_backwards_scores_zero(self):
        self.assertAlmostEqual(auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)

    def test_a_useless_confidence_scores_one_half(self):
        self.assertAlmostEqual(auroc([0.5] * 4, [1, 0, 1, 0]), 0.5)

    def test_ties_are_counted_as_half_credit(self):
        # Two right and two wrong all at the same confidence: no discrimination.
        self.assertAlmostEqual(auroc([0.99, 0.99, 0.99, 0.99], [1, 1, 0, 0]), 0.5)

    def test_auroc_needs_both_classes(self):
        with self.assertRaises(CalibrationError):
            auroc([0.9, 0.8], [1, 1])


class TemperatureTests(unittest.TestCase):
    def test_nll_prefers_the_temperature_the_data_was_generated_under(self):
        # Right answers at log-probabilities of -0.1, wrong at -2.0: the model is confident
        # and mostly right, so a temperature near 1 should beat a heavily softened one.
        logprobs = [-0.1] * 18 + [-2.0] * 2
        outcomes = [1] * 18 + [0] * 2
        tight = negative_log_likelihood(logprobs, outcomes, 1.0)
        loose = negative_log_likelihood(logprobs, outcomes, 5.0)
        self.assertLess(tight, loose)

    def test_fitting_softens_an_overconfident_model(self):
        # Stated at 0.99, right twice in ten: the scale must come down (temperature below 1).
        logprobs = [-0.01] * 10
        outcomes = [1] * 2 + [0] * 8
        temperature, _ = fit_temperature(logprobs, outcomes)
        self.assertLess(temperature, 1.0)
        self.assertLess(negative_log_likelihood(logprobs, outcomes, temperature),
                        negative_log_likelihood(logprobs, outcomes, 1.0))

    def test_fitting_sharpens_an_underconfident_model(self):
        # Stated at 0.61 and right ten times in twelve: the scale must come up.
        logprobs = [-0.5] * 10 + [-4.0] * 2
        outcomes = [1] * 10 + [0] * 2
        temperature, _ = fit_temperature(logprobs, outcomes)
        self.assertGreater(temperature, 1.0)

    def test_fitted_temperature_reduces_ece_on_held_in_data(self):
        # Confident and wrong is exactly what saturation looks like; scaling must help.
        logprobs = [-0.02] * 10
        outcomes = [1] * 2 + [0] * 8
        temperature, _ = fit_temperature(logprobs, outcomes)
        before = expected_calibration_error([confidence(p, 1.0) for p in logprobs], outcomes)
        after = expected_calibration_error([confidence(p, temperature) for p in logprobs],
                                           outcomes)
        self.assertLess(after, before)

    def test_fitting_needs_both_outcomes(self):
        with self.assertRaises(CalibrationError):
            fit_temperature([-1.0, -2.0], [1, 1])


if __name__ == "__main__":
    unittest.main()
