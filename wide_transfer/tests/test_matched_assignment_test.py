import unittest

from scipy.stats import binom

from wide_transfer.matched_assignment_test import check


class MatchedAssignmentTest(unittest.TestCase):
    def test_detect_assignment_dependence_on_a_fixed_bad_outcome_subset(self):
        matched = [[True, True]] * 40
        assigned = [1] * 20 + [0] * 20
        bad_outcome = [True] * 20 + [False] * 20
        result = check(assigned, matched, [.5, .5], [False, True], bad_outcome)
        self.assertAlmostEqual(result.upper_tail, .5 ** 20)
        self.assertAlmostEqual(result.two_sided, 2. * .5 ** 20)
        self.assertEqual(result.expected, 10.)
        self.assertEqual(result.informative_draws, 20)

    def test_known_compatible_subset_renormalizes_the_assignment_weights(self):
        result = check([0, 1, 0, 1], [[True, True, False]] * 4, [.2, .3, .5], [False, True, False])
        self.assertAlmostEqual(result.expected, 2.4)
        self.assertAlmostEqual(result.lower_tail, binom.cdf(2, 4, .6))

    def test_distinct_command_paths_give_no_conditional_label_information(self):
        result = check([0, 1], [[True, False], [False, True]], [.5, .5], [False, True])
        self.assertEqual(result.informative_draws, 0)
        self.assertEqual(result.two_sided, 1.)

    def test_invalid_logged_policy_label_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            check([1], [[True, False]], [.5, .5], [False, True])
