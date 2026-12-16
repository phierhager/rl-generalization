import unittest

import numpy as np

from wide_transfer.common_prefix_model_error import decompose, gain_interval


class CommonPrefixErrorTest(unittest.TestCase):
    def test_even_large_shared_prediction_errors_can_leave_the_gain_identified(self):
        transitions = np.tile((.9, .1), (2, 2, 2, 1))
        alternate = np.tile((.1, .9), (2, 2, 2, 1))
        rewards = np.array([[[.8, .8], [.8, .8]], [[.1, .7], [.1, .7]]])
        other_rewards = rewards.copy()
        other_rewards[0] = .02
        result = decompose((transitions, rewards), (alternate, other_rewards),
                           ((0, 0), (1, 1)), ((0, 0), (0, 0)), (1., 0.))
        self.assertAlmostEqual(result.nominal_gain, .6)
        self.assertAlmostEqual(result.comparison_gain, .6)
        self.assertAlmostEqual(result.prefix_upper, 0.)
        self.assertAlmostEqual(result.continuation_upper, 0.)

    def test_shared_transition_error_is_weighted_by_gain_sensitivity(self):
        transitions = np.tile((.9, .1), (2, 2, 2, 1))
        alternate = transitions.copy()
        alternate[0, 0, 0] = (.1, .9)
        rewards = np.array([[[.2, .2], [.2, .2]], [[.1, .65], [.1, .15]]])
        other_rewards = rewards.copy()
        other_rewards[1, 1, 1] += .15
        result = decompose((transitions, rewards), (alternate, other_rewards),
                           ((0, 0), (1, 1)), ((0, 0), (0, 0)), (1., 0.))
        self.assertAlmostEqual(result.prefix_error, -.4)
        self.assertAlmostEqual(result.prefix_upper, .4)
        self.assertAlmostEqual(result.continuation_error, .135)
        self.assertAlmostEqual(result.continuation_upper, .135)
        self.assertAlmostEqual(result.comparison_gain - result.nominal_gain, result.prefix_error + result.continuation_error)

    def test_mixed_first_disagreement_times_reconcile_to_the_total(self):
        rng = np.random.default_rng(2317)
        shape = (7, 5, 3, 5)
        nominal = rng.uniform(0., 1., shape)
        comparison = rng.uniform(0., 1., shape)
        nominal /= nominal.sum(axis=-1, keepdims=True)
        comparison /= comparison.sum(axis=-1, keepdims=True)
        candidate = rng.integers(0, 3, (7, 5))
        reference = rng.integers(0, 3, (7, 5))
        result = decompose((nominal, rng.uniform(0., 1., shape[:-1])),
                           (comparison, rng.uniform(0., 1., shape[:-1])),
                           candidate, reference, (.2,) * 5)
        delta = result.comparison_gain - result.nominal_gain
        self.assertAlmostEqual(delta, result.prefix_error + result.continuation_error)
        self.assertLessEqual(abs(delta), result.prefix_upper + result.continuation_upper + 1e-12)

    def test_reach_uncertainty_propagates_only_boundary_gain(self):
        transitions = np.tile((.55, .45), (2, 2, 2, 1))
        radii = np.full((2, 2, 2), .20)
        boundary = np.array([[[0., 0.], [0., 0.]], [[.4, .6], [-.1, .2]]])
        lower, upper = gain_interval(transitions, radii, ((0, 0), (1, 1)), ((0, 0), (0, 0)),
                                     (1., 0.), boundary)
        self.assertAlmostEqual(lower, .075)
        self.assertAlmostEqual(upper, .50)

    def test_no_disagreement_has_no_uncertainty_in_gain(self):
        transitions = np.tile((.55, .45), (2, 2, 2, 1))
        radii = np.ones((2, 2, 2))
        boundary = np.tile((-1., 1.), (2, 2, 1))
        policy = ((0, 0), (1, 1))
        self.assertEqual(gain_interval(transitions, radii, policy, policy, (1., 0.), boundary), (0., 0.))
