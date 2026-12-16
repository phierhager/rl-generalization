import unittest

from wide_transfer.path_coverage_design import allocate


class PathCoverageDesignTests(unittest.TestCase):
    def test_redundant_policies_share_the_relevant_path_weight(self):
        result = allocate([[True, False, False], [False, True, True]], [1, 1, 1], [1, 1])
        self.assertAlmostEqual(result.weights[0], .5)
        self.assertAlmostEqual(sum(result.weights[1:]), .5)
        self.assertAlmostEqual(result.minimum_rate, .5)

    def test_weighted_requirements_and_charged_costs(self):
        result = allocate([[True, False], [False, True]], [1, 3], [1, 2])
        self.assertAlmostEqual(result.weights[0], 1. / 3.)
        self.assertAlmostEqual(result.weights[1], 2. / 3.)
        self.assertAlmostEqual(result.cost_per_episode, 7. / 3.)
        self.assertAlmostEqual(result.minimum_rate, 1. / 7.)

    def test_shared_policy_can_cover_both_relevant_groups(self):
        result = allocate([[True, False, True], [False, True, True]], [2, 2, 3], [1, 1])
        self.assertAlmostEqual(result.weights[2], 1.)
        self.assertAlmostEqual(result.minimum_rate, 1. / 3.)

    def test_unrepresented_direction_has_no_logging_coverage(self):
        result = allocate([[True, False], [False, False]], [2, 3], [1, 1])
        self.assertEqual(result.minimum_rate, 0.)
        self.assertEqual(result.logging_probabilities[1], 0.)
