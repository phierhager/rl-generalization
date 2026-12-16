import unittest

from scipy.stats import binom

from wide_transfer.audit_checkpoint_power import zero_loss_requirement
from wide_transfer.exposure_harm_power import pass_probability
from wide_transfer.study import upper_binomial


class ExposureHarmPowerTests(unittest.TestCase):
    def test_zero_loss_case_reduces_to_probability_of_enough_exposures(self):
        tail, exposure, risk, draws = .001, .24, .05, 850
        minimum = zero_loss_requirement(tail, risk)
        self.assertAlmostEqual(pass_probability(draws, exposure, 0., tail, risk),
                               binom.sf(minimum - 1, draws, exposure), places=12)
        self.assertEqual(pass_probability(minimum - 1, 1., 0., tail, risk), 0.)

    def test_exact_mixture_matches_enumeration_of_the_frozen_gate(self):
        tail, risk, exposure, truth, draws = .02, .15, .7, .09, 42
        total = 0.
        for observed in range(1, draws + 1):
            probability = sum(binom.pmf(loss, observed, truth) for loss in range(observed + 1)
                              if upper_binomial(loss, observed, tail) <= risk)
            total += binom.pmf(observed, draws, exposure) * probability
        self.assertAlmostEqual(pass_probability(draws, exposure, truth, tail, risk), total, places=12)

    def test_empty_exposure_and_impossible_harm_eligibility(self):
        self.assertEqual(pass_probability(1000, 0., .03, .01), 0.)
        self.assertEqual(pass_probability(1000, 1., 1., .01), 0.)

    def test_gate_is_level_at_the_risk_limit(self):
        self.assertLessEqual(pass_probability(1500, .2, .05, .001), .001)
