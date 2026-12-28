import unittest

import numpy as np

from wide_transfer.episode_mixture import calibrated_path_factors, command_propensities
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

    def test_calibrates_group_mass_without_recovering_individual_weights(self):
        patterns = [[0, 1], [0, 2], [3, 2]]
        cal_actions = np.repeat([[0, -1], [3, -1]], [3000, 2000], axis=0)
        calibration = cal_actions, np.tile(patterns, (len(cal_actions), 1, 1)), np.ones(len(cal_actions), dtype=int)
        actions = [[0, 1], [0, 2], [3, 2]]
        evaluation = actions, np.tile(patterns, (3, 1, 1)), [2, 2, 2]
        upper = calibrated_path_factors(calibration, evaluation, alpha=.01)
        self.assertGreater(upper[0, 0], .60)
        self.assertLess(upper[0, 0], .63)
        self.assertEqual(upper[0, 0], upper[1, 0])
        np.testing.assert_array_equal(upper[:, 1], [1., 1., 1.])
        with self.assertRaisesRegex(ValueError, "no compatible policy"):
            invalid = [[4, 1], [0, 2], [3, 2]], evaluation[1], evaluation[2]
            calibrated_path_factors(calibration, invalid, alpha=.01)

    def test_selects_a_contextual_policy_with_calibrated_unknown_weights(self):
        patterns = [[0, 0], [0, 1], [0, 2]]
        contexts = np.repeat([0, 1], 20000)
        final = np.tile(np.repeat([0, 1, 2], [4000, 8000, 8000]), 2)
        commands = np.column_stack([np.zeros(len(final), dtype=int), final])
        replay = np.tile(patterns, (len(contexts), 1, 1))
        lengths = np.full(len(final), 2)
        exact = command_propensities(commands, replay, lengths, [.2, .4, .4])
        payouts = np.where(final == 0, .40, (final == contexts + 1).astype(float))
        ref = np.zeros_like(commands)
        proposals = {"contextual": np.column_stack([ref[:, 0], contexts + 1]), "unsupported": ref + [0, 3]}
        for repeats, certified in ((6000, False), (12000, True)):
            with self.subTest(calibration_draws=5 * repeats):
                cal = np.repeat(patterns, [repeats, 2 * repeats, 2 * repeats], axis=0)
                calibration = cal, np.tile(patterns, (len(cal), 1, 1)), np.full(len(cal), 2)
                logger = calibrated_path_factors(calibration, (commands, replay, lengths), alpha=.01)
                error = logger.cumprod(axis=1) - exact.cumprod(axis=1)
                self.assertGreaterEqual(error.min(), 0.)
                self.assertLess(error.max(), .01)
                result = select(payouts, commands, logger, lengths, ref, proposals, reference_harm_upper=0.,
                                harm_below=.25, gain_target=.35, risk_limit=.05, alpha=.04, cap=5.)
                self.assertEqual(result.certified, certified)
                self.assertEqual(result.probabilities[1], float(certified))
                self.assertGreater(result.bounds[1].gain_lower, .50)
                self.assertLess(result.bounds[2].gain_lower, 0.)
                if certified:
                    adjusted = calibrated_path_factors(calibration, (commands, replay, lengths),
                                                       alpha=.01, hidden_odds_limit=1.004)
                    guarded = select(payouts, commands, adjusted, lengths, ref, proposals, reference_harm_upper=0.,
                                     harm_below=.25, gain_target=.35, risk_limit=.05, alpha=.04, cap=5.)
                    bound = guarded.bounds[1]
                    self.assertFalse(guarded.certified)
                    self.assertLess(bound.episode_harm_upper, .05)
                    self.assertGreater(bound.episode_harm_upper / bound.disagreement_lower, .05)

    def test_context_dependent_logger_can_falsely_certify_when_pooled(self):
        patterns = np.array([[0, 0], [0, 1]])
        context = np.repeat([0, 1], 40_000)
        actions = np.repeat(np.tile(patterns, (2, 1)), [400, 39600, 39600, 400], axis=0)
        replay = np.tile(patterns, (len(actions), 1, 1))
        lengths = np.full(len(actions), 2)
        logging = actions, replay, lengths
        ref = np.zeros_like(actions)
        payouts = np.where(actions[:, 1] == 0, .60, (context == 0).astype(float))
        proposals = dict(candidate=ref + [0, 1])

        settings = dict(reference_harm_upper=0., harm_below=.25, gain_target=.15, risk_limit=.05, alpha=.04, cap=5.)
        pooled = calibrated_path_factors(logging, logging, alpha=.01)
        calibrated = calibrated_path_factors(logging, logging, alpha=.01, contexts=(context, context))
        exact = command_propensities(actions, replay, lengths, np.where(context[:, None] == 0, [.01, .99], [.99, .01]))
        self.assertTrue(np.all(np.prod(calibrated, axis=1) >= np.prod(exact, axis=1)))
        self.assertTrue(np.any(np.prod(pooled, axis=1) < np.prod(exact, axis=1)))

        wrong = select(payouts, actions, pooled, lengths, ref, proposals, **settings)
        checked = select(payouts, actions, calibrated, lengths, ref, proposals, **settings)
        self.assertTrue(wrong.certified)
        self.assertGreater(wrong.bounds[1].gain_lower, .35)
        self.assertLess(wrong.bounds[1].episode_harm_upper, .042)
        self.assertFalse(checked.certified)
        self.assertLess(checked.bounds[1].gain_lower, -.10)
        self.assertGreater(checked.bounds[1].episode_harm_upper, .50)

        adjusted = calibrated_path_factors(logging, logging, alpha=.01, hidden_odds_limit=99.)
        self.assertTrue(np.all(np.prod(adjusted, axis=1) >= np.prod(exact, axis=1)))
        guarded = select(payouts, actions, adjusted, lengths, ref, proposals, **settings)
        self.assertFalse(guarded.certified)
        self.assertGreater(guarded.bounds[1].episode_harm_upper, .50)

    def test_hidden_assignment_allowance_grows_nested_group_bounds(self):
        patterns = [[0, 1], [0, 2], [3, 2]]
        cal_actions = np.repeat([[0, 1], [0, 2], [3, 2]], [2000, 2500, 500], axis=0)
        calibration = cal_actions, np.tile(patterns, (len(cal_actions), 1, 1)), np.full(len(cal_actions), 2)
        evaluation = patterns, np.tile(patterns, (3, 1, 1)), np.full(3, 2)
        nominal = calibrated_path_factors(calibration, evaluation, alpha=.01).cumprod(axis=1)
        adjusted = calibrated_path_factors(calibration, evaluation, alpha=.01, hidden_odds_limit=2.)
        np.testing.assert_allclose(adjusted.cumprod(axis=1), 2 * nominal / (1 + nominal))
        self.assertTrue(np.all(adjusted <= 1.))

    def test_context_absent_from_calibration_uses_unit_prefix_upper_bound(self):
        patterns = np.array([[0, 0], [0, 1]])
        cal = np.repeat(patterns, [40, 60], axis=0)
        calibration = cal, np.tile(patterns, (len(cal), 1, 1)), np.full(len(cal), 2)
        evaluation = patterns, np.tile(patterns, (2, 1, 1)), np.full(2, 2)
        factors = calibrated_path_factors(calibration, evaluation, alpha=.01, contexts=(np.zeros(len(cal), dtype=int), [0, 1]))
        self.assertLess(factors[0].prod(), 1.)
        np.testing.assert_array_equal(factors[1], [1., 1.])
