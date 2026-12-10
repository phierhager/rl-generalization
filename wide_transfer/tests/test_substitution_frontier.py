"""Verify count-mixture identities and a sharp protected frontier."""

from collections import defaultdict
from itertools import product
from statistics import mean
import unittest

import numpy as np
from scipy.stats import binom

from wide_transfer.substitution_frontier import best_count_distribution, best_mixture, independent_limit, simultaneous_bounds


class SubstitutionFrontierTest(unittest.TestCase):
    def test_count_mixture_reproduces_interacting_decision_masks(self):
        rates = defaultdict(list)
        direct = 0.
        p = .23
        for mask in product((0, 1), repeat=4):
            count = sum(mask)
            gain = .75 if mask[0] == mask[3] and mask[1] else -.25
            rates[count].append(gain)
            direct += gain * p ** count * (1 - p) ** (4 - count)
        weights = binom.pmf(np.arange(5), 4, p)
        combined, _, _ = simultaneous_bounds(weights, [mean(rates[k]) for k in range(5)], np.zeros(5))
        self.assertAlmostEqual(combined, direct)

    def test_verified_count_preserves_gain_under_joint_risk_limit(self):
        counts = np.arange(65)
        gains = np.where(counts == 0, 0., np.where(counts <= 2, .75, -.25))
        harm = (counts > 2).astype(float)
        p = independent_limit(64, 2, .05)
        mixture = binom.pmf(counts, 64, p)
        gain, uncond, cond = simultaneous_bounds(mixture, gains, harm)
        self.assertAlmostEqual(cond, .05)
        self.assertLessEqual(uncond, .05)
        self.assertLess(gain, .8 * .75)
        best = best_count_distribution(gains, harm, .8 * .75, .05)
        self.assertAlmostEqual(counts @ best, .95 * 2 + .05 * 64)
        lower, uncond, cond = simultaneous_bounds(best, gains, harm)
        self.assertAlmostEqual(lower, .7)
        self.assertAlmostEqual(uncond, .05)
        self.assertAlmostEqual(cond, .05)

    def test_measured_displacement_respects_joint_harm_and_exposure(self):
        fit = best_mixture([0., .20, .10], [0., .5, .4], [0., .04, 0.], [0., .2, .8],
                           [0., .04, 0.], .3, .05)
        np.testing.assert_allclose(fit, [0., 4 / 7, 3 / 7])
        self.assertLess(fit[1] * .04, .05)
        self.assertAlmostEqual(fit[1] * .04 / (fit[1] * .2 + fit[2] * .8), .05)


if __name__ == "__main__":
    unittest.main()
