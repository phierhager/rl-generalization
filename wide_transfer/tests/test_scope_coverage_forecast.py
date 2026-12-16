import unittest
from itertools import product
from math import prod

from scipy.stats import binom

from wide_transfer.scope_coverage_forecast import forecast


class ScopeCoverageForecastTests(unittest.TestCase):
    def test_admission_probability_matches_all_small_histories(self):
        probabilities = (.21, .09, .70)
        expected = sum(prod(probabilities[item] for item in history) for history in product(range(3), repeat=4)
                       if history.count(0) >= 2 and 1 not in history)
        result = forecast([.3], [.3], 4, 2)
        self.assertAlmostEqual(result.acceptance[0], expected)
        self.assertAlmostEqual(result.exposure, .3 * expected)
        self.assertAlmostEqual(result.conditional_harm, .3)

    def test_all_benign_keys_use_the_exact_binomial_coverage(self):
        result = forecast([.85 / 45] * 45, [0.] * 45, 16, 3)
        self.assertAlmostEqual(result.exposure, .85 * binom.sf(2, 16, .85 / 45))
        self.assertEqual(result.raw_harm, 0.)

    def test_grouping_shares_vetoes_and_raw_harm(self):
        split = forecast([.7, .2], [0., .25], 16, 3)
        shared = forecast([.7, .2], [0., .25], 16, 3, [0, 0])
        self.assertEqual(shared.acceptance[0], shared.acceptance[1])
        self.assertLess(split.conditional_harm, .05)
        self.assertGreater(shared.conditional_harm, .05)

    def test_no_exposure_or_unattainable_repeats(self):
        self.assertIsNone(forecast([0.], [.5], 16, 3).conditional_harm)
        self.assertIsNone(forecast([1.], [1.], 16, 3).conditional_harm)
        self.assertEqual(forecast([1.], [0.], 3, 4).exposure, 0.)
