import unittest

from wide_transfer.matched_trial_budget import support_budget


class MatchedTrialBudgetTests(unittest.TestCase):
    def test_one_intervention_can_support_two_compatible_candidates(self):
        result = support_budget([(0, 0)], 3)
        self.assertEqual((result.uniform, result.planned, result.optimal, result.unrestricted), (2., 2., 2., 2.))

    def test_distinct_paths_compete_for_the_same_three_trials(self):
        result = support_budget([(0, 1, 2)], 3)
        self.assertAlmostEqual(result.uniform, 1. / 9.)
        self.assertAlmostEqual(result.planned, 4. / 9.)
        self.assertAlmostEqual(result.optimal, 4. / 9.)
        self.assertAlmostEqual(result.unrestricted, 1.)
        self.assertAlmostEqual(result.credit_upper, 1.)

    def test_heuristic_and_exact_allocation_use_the_same_exploration_floor(self):
        paths = [(0, 1, 2, -1, -1, 2), (-1, 1, 2, 0, 0, 3), (0, 2, 3, -1, 2, -1), (0, 1, -1, 2, -1, 2)]
        result = support_budget(paths, 18)
        self.assertAlmostEqual(result.planned, 4.6520322221535455)
        self.assertLess(result.uniform, result.planned)
        self.assertLess(result.planned, result.optimal)
        self.assertLess(result.optimal, result.unrestricted)
        self.assertLessEqual(result.unrestricted, result.credit_upper)
