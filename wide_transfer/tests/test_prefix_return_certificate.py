"""Check gain certification when the candidate has no complete logged paths."""

import unittest

import numpy as np

from wide_transfer.prefix_return_certificate import gain_lower, harm_upper, prefix_scores


class PrefixReturnCertificateTest(unittest.TestCase):
    def test_supported_prefix_retains_paid_gain_before_an_absent_action(self):
        n = 4096
        actions = np.column_stack((np.arange(n) % 2, np.zeros(n, dtype=int)))
        rewards = np.column_stack((.6 * actions[:, 0], np.full(n, .2)))
        behavior = np.broadcast_to([[.5, .5], [1., 0.]], (n, 2, 2))
        policy = np.broadcast_to([[0., 1.], [0., 1.]], behavior.shape)
        inaccurate = np.broadcast_to([[.2, .4], [.75, .9]], behavior.shape)
        limits = [[0., 1.], [0., 1.]]
        candidate = prefix_scores(rewards, actions, behavior, policy, inaccurate, [0., 0.], limits, limits, 2.)
        reference = prefix_scores(rewards, actions, behavior, behavior, inaccurate, [1., 1.], limits, limits, 2.)
        self.assertAlmostEqual(float(candidate.estimates.mean()), .6)
        self.assertAlmostEqual(float(reference.estimates.mean()), .5)
        certified = gain_lower(candidate, reference, .05)
        self.assertGreater(certified, .05)
        self.assertLessEqual(certified, .1)
        alternative = np.broadcast_to([[.2, .8], [.2, 0.]], behavior.shape)
        equivalent = prefix_scores(rewards, actions, behavior, policy, alternative, [0., 0.], limits, limits, 2.)
        self.assertAlmostEqual(float(equivalent.estimates.mean()), .6)

    def test_already_secured_payoff_can_rule_out_later_harm(self):
        n = 4096
        actions = np.column_stack((np.arange(n) % 2, np.zeros(n, dtype=int)))
        losses = np.column_stack((np.zeros(n), 1 - actions[:, 0]))
        behavior = np.broadcast_to([[.5, .5], [1., 0.]], (n, 2, 2))
        policy = np.broadcast_to([[0., 1.], [0., 1.]], behavior.shape)
        predictions = np.zeros(behavior.shape)
        limits = [[0., 1.], [0., 1.]]
        certified_boundary = np.column_stack((np.ones(n), 1 - actions[:, 0]))
        certified = prefix_scores(losses, actions, behavior, policy, predictions,
                                  certified_boundary, limits, limits, 2.)
        uncertain = prefix_scores(losses, actions, behavior, policy, predictions,
                                  [1., 1.], limits, limits, 2.)
        self.assertLessEqual(harm_upper(certified, .025), .05)
        self.assertEqual(harm_upper(uncertain, .025), 1.)

    def test_prefix_cap_stops_before_the_action_that_exceeds_it(self):
        behavior = [[[.75, .25]]]
        policy = [[[0., 1.]]]
        limits = [[0., 1.]]
        scores = prefix_scores([[1.]], [[1]], behavior, policy, [[[1., 1.]]], [.2], limits, limits, 2.)
        self.assertAlmostEqual(float(scores.estimates[0]), .2)

    def test_zero_prefix_weight_survives_a_numerically_rare_logged_action(self):
        epsilon = np.nextafter(0., 1.)
        behavior = [[[1., 0.], [1., epsilon]]]
        policy = [[[0., 1.], [0., 1.]]]
        limits = [[0., 1.], [0., 1.]]
        scores = prefix_scores([[0., 0.]], [[0, 1]], behavior, policy, [[[0., 0.], [0., 0.]]],
                               [0., 0.], limits, limits, 2.)
        self.assertEqual(float(scores.estimates[0]), 0.)


if __name__ == "__main__":
    unittest.main()
