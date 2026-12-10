"""Check that the paired certificate charges only directional missing returns."""

import unittest

import numpy as np

from wide_transfer.paired_trajectory_certificate import (certify_paired, first_disagreement_bounds, paired_harm_upper,
                                                         prefix_distance_upper, replay_disagreement_bounds)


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

    def test_common_continuation_preserves_prefix_overlap_without_suffix_coverage(self):
        # A common first command reveals which log branch is live. On 90% of
        # paths both policies use an identical continuation absent from the log.
        counts = [9000, 500, 500]
        gains = np.repeat([.5, 1., 0.], counts)
        candidate = np.repeat([0., 1., 0.], counts)
        reference = np.repeat([0., 0., 1.], counts)
        behavior = np.repeat([1., .5, .5], counts)
        common = np.repeat([1., 0., 0.], counts)
        prefix = prefix_distance_upper(candidate + common, reference + common, behavior, 1., .025)
        direct = certify_paired(gains, candidate, reference, behavior, 0., 1., 2., .025)
        paired = certify_paired(gains, candidate, reference, behavior, 0., 1., 2., .025, prefix)
        self.assertLess(direct.gain_lower, 0.)
        self.assertGreaterEqual(prefix, .1)
        self.assertLess(prefix, .11)
        self.assertGreater(paired.gain_lower, .06)
        self.assertLessEqual(paired.gain_lower, .1)

    def test_shared_prefix_can_certify_gain_and_episode_harm_together(self):
        counts = [9000, 500, 500]
        payouts = np.repeat([.7, 1., .5], counts)
        candidate = np.repeat([0., 1., 0.], counts)
        reference = np.repeat([0., 0., 1.], counts)
        behavior = np.repeat([1., .5, .5], counts)
        common = np.repeat([1., 0., 0.], counts)
        tail = .05 / 3
        distance = prefix_distance_upper(candidate + common, reference + common, behavior, 1., tail)
        gain = certify_paired(payouts, candidate, reference, behavior, 0., 1., 2., tail, distance)
        risk = paired_harm_upper(payouts < .5, candidate, reference, behavior, 0., 2., tail, distance_upper=distance)
        self.assertGreater(gain.gain_lower, .02)
        self.assertLess(risk, .05)
        self.assertGreater(risk, 0.)

        behavior_upper = np.repeat([1., .55, .55], counts)
        conservative = prefix_distance_upper(candidate + common, reference + common, behavior_upper, 1., tail)
        conservative_gain = certify_paired(payouts, candidate, reference, behavior_upper, 0., 1., 2., tail, conservative)
        conservative_harm = paired_harm_upper(payouts < .5, candidate, reference, behavior_upper, 0., 2., tail,
                                            distance_upper=conservative)
        self.assertGreater(conservative_gain.gain_lower, .01)
        self.assertLess(conservative_gain.gain_lower, gain.gain_lower)
        self.assertGreater(conservative_harm, risk)
        self.assertLess(conservative_harm, .05)

    def test_logged_agreement_can_bound_paired_distance(self):
        unit = np.ones(4000)
        result = certify_paired(unit, unit, unit, unit, 0., 1., 1., .05)
        self.assertLess(result.policy_distance_upper, .01)
        self.assertEqual(result.gain_lower, -result.policy_distance_upper)

    def test_checks_observed_equality_outside_activation(self):
        with self.assertRaises(ValueError):
            certify_paired([1.], [1.], [0.], [1.], 0., 1., 1., .05, activation=[False])

    def test_first_disagreement_uses_only_actions_before_the_divergence(self):
        changed = np.arange(10000) >= 9000
        stopped_probability = np.ones(len(changed))
        bounds = first_disagreement_bounds(changed, ~changed, stopped_probability, 1., .025)
        self.assertLess(bounds.lower, .1)
        self.assertGreater(bounds.lower, .09)
        self.assertGreater(bounds.upper, .1)
        self.assertLess(bounds.upper, .11)
        # The logged branch after disagreement does not follow either policy.
        signed = (~changed).astype(float)
        score = certify_paired(np.zeros(len(changed)), signed, signed, stopped_probability,
                               0., 1., 1., .025, bounds.upper)
        self.assertLessEqual(score.gain_lower, 0.)

    def test_logged_replay_ignores_commands_after_leaving_the_shared_history(self):
        actions = np.tile([[0, 2], [0, 1], [2, 1], [0, -1]], (1000, 1))
        candidate = np.tile([[0, 0], [0, 1], [0, 1], [0, -1]], (1000, 1))
        reference = np.tile([[0, 1], [0, 1], [0, 0], [0, 2]], (1000, 1))
        logging = np.tile([[.75, .001], [1., 1.], [.001, .001], [1., np.nan]], (1000, 1))
        lengths = np.tile([2, 2, 2, 1], 1000)
        reached = np.tile([True, False, False, False], 1000)
        completed = np.tile([False, True, False, True], 1000)
        stopped = np.tile([.75, 1., 1., 1.], 1000)
        expected = first_disagreement_bounds(reached, completed, stopped, 2., .05)
        self.assertGreater(expected.lower, .2)
        self.assertEqual(replay_disagreement_bounds(actions, candidate, reference, logging, lengths, 2., .05), expected)


if __name__ == "__main__":
    unittest.main()
