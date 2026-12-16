import unittest

from scipy.stats import binom

from wide_transfer.matched_assignment_test import check, check_sequential, selected_loss_power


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

    def test_sequential_rejection_with_weights_based_on_earlier_labels(self):
        observed = [False, True] * 30
        earlier = [False, *observed[:-1]]
        probabilities = [.65 if prior else .35 for prior in earlier]
        low_outcome = [False, True] * 30
        result = check_sequential(observed, probabilities, low_outcome, alpha=.01)
        self.assertEqual(result.informative_draws, 30)
        self.assertIsNotNone(result.first_rejection)
        self.assertLess(result.first_rejection, 60)

    def test_deterministic_conditional_labels_supply_no_sequential_evidence(self):
        result = check_sequential([True, False] * 20, [1., 0.] * 20)
        self.assertEqual(result.informative_draws, 0)
        self.assertIsNone(result.first_rejection)
        self.assertAlmostEqual(result.max_log_e, 0.)

    def test_loss_subset_power_uses_jointly_compatible_and_adverse_trials(self):
        self.assertEqual(selected_loss_power(120, 0., 0., .1), 0.)
        self.assertEqual(selected_loss_power(120, .6, 0., 0.), 0.)
        # With .05/6 testing error, eight losses from the same label suffice.
        self.assertAlmostEqual(selected_loss_power(128, .6, 0., .1, alpha=.05 / 6.),
                               binom.sf(7, 128, .03))
