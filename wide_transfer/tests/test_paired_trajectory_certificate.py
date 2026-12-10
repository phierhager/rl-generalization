"""Check that the paired certificate charges only directional missing returns."""

import unittest

import numpy as np

from wide_transfer.paired_trajectory_certificate import certify_paired


class PairedTrajectoryCertificateTest(unittest.TestCase):
    def test_paired_gain_can_cancel_a_shared_unsupported_trajectory(self):
        payouts = np.repeat([.5, 1., 0.], [3600, 200, 200])
        candidate = np.repeat([0., 1., 0.], [3600, 200, 200])
        reference = np.repeat([0., 0., 1.], [3600, 200, 200])
        behavior = np.repeat([1., .5, .5], [3600, 200, 200])
        activation = np.arange(4000) >= 3600
        paired = certify_paired(payouts, candidate, reference, behavior, 0., 1., 2., .05, activation=activation)
        self.assertGreaterEqual(paired.policy_distance_upper, .1)
        self.assertLess(paired.policy_distance_upper, .12)
        self.assertGreater(paired.gain_lower, .06)
        self.assertLessEqual(paired.gain_lower, .1)
        swapped = certify_paired(payouts, reference, candidate, behavior, 0., 1., 2., .05, .1)
        self.assertAlmostEqual(swapped.gain_lower, -.1)

    def test_paired_gain_charges_unseen_directions(self):
        missing = certify_paired([0., 0.], [0., 0.], [0., 0.], [1., 1.], 0., 1., 2., .05, .25)
        self.assertEqual(missing.gain_lower, -.25)
        identical = certify_paired([0., 0.], [0., 0.], [0., 0.], [1., 1.], 0., 1., 2., .05, 0.)
        self.assertEqual(identical.gain_lower, 0.)

    def test_logged_agreement_can_bound_paired_distance(self):
        unit = np.ones(4000)
        result = certify_paired(unit, unit, unit, unit, 0., 1., 1., .05)
        self.assertLess(result.policy_distance_upper, .01)
        self.assertEqual(result.gain_lower, -result.policy_distance_upper)

    def test_checks_observed_equality_outside_activation(self):
        with self.assertRaises(ValueError):
            certify_paired([1.], [1.], [0.], [1.], 0., 1., 1., .05, activation=[False])


if __name__ == "__main__":
    unittest.main()
