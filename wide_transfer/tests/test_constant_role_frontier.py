import unittest

from wide_transfer.constant_role_frontier import largest_role, operational_harm, survival


class ConstantRoleFrontierTest(unittest.TestCase):
    def test_survival_sum_matches_loss_count_average(self):
        counts = [0, 0, 1, 2, 2, 3]
        bounds = survival(counts, 3, .01)
        for probability in (0., .025, .5, .9, 1.):
            expected = sum(1. - (1. - probability) ** count for count in counts) / len(counts)
            self.assertAlmostEqual(operational_harm(probability, bounds.mean), expected)
            self.assertLessEqual(operational_harm(probability, bounds.lower), expected)
            self.assertGreaterEqual(operational_harm(probability, bounds.upper), expected)

    def test_exact_constant_assignment_ceiling(self):
        self.assertAlmostEqual(largest_role(.05, (.5, 0.)), .1)
        self.assertAlmostEqual(largest_role(.05, (1., 1.)), 1. - .95 ** .5)
        self.assertEqual(largest_role(.05, (.03, .02)), 1.)

    def test_rejects_invalid_summaries(self):
        with self.assertRaises(ValueError):
            survival([0, 1, 3], 2, .01)
        with self.assertRaises(ValueError):
            largest_role(.05, (.03, .5))
