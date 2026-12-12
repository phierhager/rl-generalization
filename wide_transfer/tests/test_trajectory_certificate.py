import unittest

import numpy as np

from wide_transfer.trajectory_certificate import certify


class TrajectoryCertificateTests(unittest.TestCase):
    def test_charges_worst_case_payout_on_missing_paths(self):
        matches = np.arange(2000) < 1800
        payouts = np.where(matches, .9, .25)
        conservative = certify(payouts, matches, np.ones(2000), .25, 0, 1, .01)
        protected = certify(payouts, matches, np.ones(2000), .25, .25, 1, .01)
        self.assertGreater(conservative.gain_lower, 0)
        self.assertLessEqual(conservative.gain_lower, .9 * .9 - .25)
        self.assertGreater(conservative.harm_upper, .05)
        self.assertEqual(protected.harm_upper, 0)
        self.assertGreater(protected.gain_lower, conservative.gain_lower)

    def test_weights_are_clipped_before_building_bounds(self):
        matches = np.arange(2000) < 200
        result = certify(np.ones(2000), matches, np.full(2000, .1), .25, 0, 2, .01)
        self.assertAlmostEqual(result.mean_covered_mass, .2)
        self.assertLessEqual(result.gain_lower, -.05)
        self.assertGreaterEqual(result.harm_upper, .8)

    def test_requires_logged_path_probabilities(self):
        with self.assertRaises(ValueError):
            certify([.9], [True], [0], .25, 0, 2, .01)
