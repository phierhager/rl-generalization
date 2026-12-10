import unittest

import numpy as np

from wide_transfer.episode_mixture import command_propensities
from wide_transfer.offline_displacement import select


class EpisodeMixtureTest(unittest.TestCase):
    def test_conditioning_retains_only_policies_that_match_the_observed_prefix(self):
        actions = [[0, 1, 7], [0, 2, -1], [0, 1, -1]]
        policies = np.tile([[0, 1, 7], [0, 1, 8], [0, 2, 6]], (3, 1, 1))
        weights = [[.2, .5, .3], [.25, .25, .5], [.1, .8, .1]]
        props = command_propensities(actions, policies, [3, 2, 2], weights)
        np.testing.assert_allclose(props, [[1., .7, .2 / .7], [1., .5, 1.], [1., .9, 1.]])
        np.testing.assert_allclose(props.prod(axis=1), [.2, .5, .9])
        with self.assertRaises(ValueError):
            command_propensities(actions, policies, [3, 3, 2], weights)

    def test_recombines_supported_trajectories_into_a_new_public_policy(self):
        contexts = np.repeat([0, 1], 20000)
        final = np.tile(np.repeat([0, 1, 2], [4000, 8000, 8000]), 2)
        commands = np.column_stack([np.zeros(len(final), dtype=int), final])
        ref = np.zeros_like(commands)
        policies = np.stack([ref, ref + [0, 1], ref + [0, 2]], axis=1)
        lengths = np.full(len(final), 2, dtype=int)
        logging = command_propensities(commands, policies, lengths, [.2, .4, .4])
        payouts = np.where(final == 0, .40, (final == contexts + 1).astype(float))
        proposals = {
            "contextual": np.column_stack([ref[:, 0], contexts + 1]),
            "unsupported": ref + [0, 3],
            "unconditional": ref + [0, 1],
        }
        comparison = select(payouts, commands, logging, lengths, ref, proposals, reference_harm_upper=0.,
                            harm_below=.25, gain_target=.35, risk_limit=.05, alpha=.05, cap=5.)
        self.assertTrue(comparison.certified)
        self.assertGreater(comparison.probabilities[1], .95)
        self.assertGreater(comparison.bounds[1].gain_lower, .50)
        self.assertLess(comparison.bounds[2].gain_lower, 0.)
        self.assertGreater(comparison.bounds[3].episode_harm_upper, .5)
