from itertools import combinations, product
import unittest

import numpy as np

from wide_transfer.decision_separation import (Alternatives, common_frontier, fixed_schedule_frontier, history_frontier,
                                               joint_separation, pair_separation)
from wide_transfer.probe_harm_frontier import optimum, stopping_rules
from wide_transfer.protected_decision_frontier import Probe, solve


class JointSeparationTests(unittest.TestCase):
    def test_joint_conflict_with_all_pairs_compatible(self):
        gain = np.c_[np.zeros(3), np.ones((3, 3)) - 2 * np.eye(3)]
        harm = gain < 0
        exposure = np.broadcast_to([0, 1, 1, 1], gain.shape)
        for pair in combinations(range(3), 2):
            keep = list(pair)
            subset = Alternatives(gain[keep], harm[keep], exposure[keep], np.ones(2))
            self.assertEqual(pair_separation(subset, .8), 0.)
            self.assertEqual(joint_separation(subset, .8), 0.)
        all_worlds = Alternatives(gain, harm, exposure, np.ones(3))
        self.assertEqual(common_frontier(all_worlds)[0], 0.)
        self.assertAlmostEqual(joint_separation(all_worlds, .8), 34 / 135)

    def test_two_worlds_scale_pair_separation_by_prior(self):
        gain = np.c_[np.zeros(2), np.eye(2)]
        worlds = Alternatives(gain, np.zeros_like(gain), np.ones_like(gain), np.ones(2))
        pair = pair_separation(worlds, .8)
        self.assertAlmostEqual(joint_separation(worlds, .8), .5 * pair)
        self.assertAlmostEqual(joint_separation(worlds, .8, prior=(.2, .8)), 2 * .2 * .8 * pair)

    def test_infeasible_world_has_no_admissible_channel(self):
        gain = np.array([[1., 0.], [0., 0.]])
        worlds = Alternatives(gain, np.zeros_like(gain), np.ones_like(gain), np.ones(2))
        self.assertIsNone(joint_separation(worlds, .8))

    def test_observed_history_frontier_matches_exact_partial_revelation(self):
        gain = np.c_[np.zeros(3), np.ones((3, 3)) - 2 * np.eye(3)]
        exposure = np.broadcast_to([0, 1, 1, 1], gain.shape)
        worlds = Alternatives(gain, gain < 0, exposure, np.ones(3))
        for revealed in (0., .1, .7, 34 / 45, .9, 1.):
            likelihood = np.c_[np.full(3, 1. - revealed), revealed * np.eye(3)]
            fraction, rule = history_frontier(worlds, likelihood)
            exact = revealed + min(1. - revealed, .15, (3 / 17) * revealed) / 3
            self.assertAlmostEqual(fraction, exact)
            deployed = likelihood @ rule
            harm = (deployed * worlds.harm).sum(axis=1)
            exposure = (deployed * worlds.exposure).sum(axis=1)
            self.assertTrue(np.all(harm <= .05 * exposure + 1e-12))

    def test_adaptive_probes_beat_every_fixed_two_probe_schedule(self):
        gain = np.c_[np.zeros(4), 2 * np.eye(4) - np.ones((4, 4))]
        exposed = np.broadcast_to([0, 1, 1, 1, 1], gain.shape)
        worlds = Alternatives(gain, gain < 0, exposed, np.ones(4))
        group = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        first = np.array([[1., 0.], [0., 1.], [.5, .5], [.5, .5]])
        second = np.array([[.5, .5], [.5, .5], [1., 0.], [0., 1.]])
        laws = (group, first, second)
        probes = tuple(Probe(1, likelihood) for likelihood in laws)
        self.assertAlmostEqual(solve(worlds, probes, 0).oracle_fraction, 0.)
        result = solve(worlds, probes, 2)
        self.assertAlmostEqual(result.oracle_fraction, 1.)
        np.testing.assert_allclose(result.expected_probe_cost, np.full(4, 2.))

        fixed, schedules = [], []
        for one, two in product(laws, repeat=2):
            law = (one[:, :, None] * two[:, None, :]).reshape(4, 4)
            schedules.append(law)
            # Knowing the fixed schedule and ignoring harm only increases the bound.
            fixed.append((law.T @ gain / 4).max(axis=1).sum())
        self.assertAlmostEqual(max(fixed), .5)
        self.assertAlmostEqual(fixed_schedule_frontier(worlds, schedules), .5)

    def test_an_unneeded_probe_uses_no_budget(self):
        gain = np.array([[0., 1.], [0., 1.]])
        worlds = Alternatives(gain, np.zeros_like(gain), np.ones_like(gain), np.ones(2))
        result = solve(worlds, (Probe(2, np.eye(2)),), 4)
        self.assertAlmostEqual(result.oracle_fraction, 1.)
        np.testing.assert_array_equal(result.expected_probe_cost, np.zeros(2))

    def test_paid_probe_and_release_harm_share_the_budget(self):
        gain = np.array([[0., 1.], [0., -1.]])
        worlds = Alternatives(gain, gain < 0, np.array([[0., 1.], [0., 1.]]), np.array([1., 0.]))
        signal, hazard, budget = .05, .025, 8
        likelihood = np.array([[signal, 0., 0., 1. - signal], [0., signal, hazard, 1. - signal - hazard]])
        probe = Probe(1, likelihood, frozenset({2}))
        expected = list(stopping_rules(signal, hazard, budget))
        for conditional in (True, False):
            result = solve(worlds, (probe,), budget, conditional=conditional)
            self.assertAlmostEqual(result.oracle_fraction, optimum(expected, .05, conditional)['gain'])
            self.assertEqual(result.paid_harm[0], 0.)
            self.assertAlmostEqual(result.paid_harm[1], .05)

    def test_rare_ambiguous_evidence_preserves_conditional_abstention(self):
        gain = np.array([[0., 1.], [0., 0.]])
        harm = np.array([[0., 0.], [0., 1.]])
        exposure = np.broadcast_to([0., 1.], gain.shape)
        worlds = Alternatives(gain, harm, exposure, np.array([1., 0.]))
        likelihood = np.array([[.8, .2], [1e-12, 1. - 1e-12]])
        self.assertEqual(history_frontier(worlds, likelihood)[0], 0.)
        self.assertEqual(solve(worlds, (Probe(1, likelihood),), 1).oracle_fraction, 0.)


if __name__ == "__main__":
    unittest.main()
