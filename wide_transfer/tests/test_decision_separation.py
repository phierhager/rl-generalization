from itertools import combinations
import unittest

import numpy as np

from wide_transfer.decision_separation import Alternatives, common_frontier, joint_separation, pair_separation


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


if __name__ == "__main__":
    unittest.main()
