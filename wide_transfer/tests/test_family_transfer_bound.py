import unittest

from scipy.stats import binom

from wide_transfer.family_transfer_bound import all_confirmed_draws, confirmation_power, family_pass_lower


class FamilyTransferBoundTest(unittest.TestCase):
    def test_population_targets_require_enough_whole_families(self):
        settings = dict(false_confirmation=.05, tail=.05)
        for target, expected in ((.80, 15), (.90, 31)):
            self.assertEqual(all_confirmed_draws(target, **settings), expected)
            self.assertGreaterEqual(family_pass_lower(expected, expected, **settings), target)
            self.assertLess(family_pass_lower(expected - 1, expected - 1, **settings), target)
        self.assertLess(family_pass_lower(3, 3, **settings), .35)
        self.assertEqual(all_confirmed_draws(1e-20, false_confirmation=0., tail=.05), 1)

    def test_correction_covers_when_bad_families_confirm_at_the_error_limit(self):
        settings = dict(false_confirmation=.05, tail=.05)
        true_rate = .60
        confirmed_rate = true_rate + (1. - true_rate) * settings['false_confirmation']
        for size in (5, 23, 100):
            results = [n for n in range(size + 1) if family_pass_lower(n, size, **settings) > true_rate]
            probability = sum(binom.pmf(n, size, confirmed_rate) for n in results)
            self.assertLessEqual(probability, settings['tail'])

    def test_need_valid_counts_and_error_bounds(self):
        with self.assertRaises(ValueError):
            family_pass_lower(4, 3, false_confirmation=.05, tail=.05)
        with self.assertRaises(ValueError):
            all_confirmed_draws(.8, false_confirmation=1., tail=.05)

    def test_plan_for_imperfect_confirmation_of_truly_successful_families(self):
        settings = dict(false_confirmation=.05, tail=.05)
        cutoff, power = confirmation_power(93, .8, .95, .95, **settings)
        self.assertEqual(cutoff, 82)
        self.assertAlmostEqual(power, .8064379431)
        self.assertTrue(all(confirmation_power(size, .8, .95, .95, **settings)[1] < .8 for size in range(1, 93)))
        self.assertLessEqual(confirmation_power(200, .9, .95, .95, **settings)[1], .05)
