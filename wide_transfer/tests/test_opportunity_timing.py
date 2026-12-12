import unittest

from wide_transfer.opportunity_timing import coverage, safe_single_intervention


class OpportunityTimingTests(unittest.TestCase):
    def test_uninformative_readings_reproduce_best_fixed_schedule(self):
        result = coverage((.10, .14, .25, .05, .46), 2, .4, .4)
        self.assertAlmostEqual(result.scheduled, .71)
        self.assertAlmostEqual(result.observed, .71)

    def test_perfect_reading_needs_one_intervention(self):
        result = coverage((1. / 45,) * 45, 1, 1., 0.)
        self.assertAlmostEqual(result.scheduled, 1. / 45)
        self.assertAlmostEqual(result.observed, 1.)

    def test_two_decisions_match_the_exact_accept_or_wait_calculation(self):
        result = coverage((.5, .5), 1, .8, .3)
        self.assertEqual(result.scheduled, .5)
        self.assertAlmostEqual(result.observed, .75)

    def test_zero_and_full_intervention_budgets(self):
        self.assertEqual(coverage((.2, .3, .5), 0, .9, .1).observed, 0.)
        self.assertAlmostEqual(coverage((.2, .3, .5), 3, .7, .1).observed, 1.)

    def test_uninformative_readings_limit_success_to_harm_odds(self):
        result = safe_single_intervention(5, .3, .3, .05)
        self.assertAlmostEqual(result.success, .0125)
        self.assertAlmostEqual(result.success, result.success_upper)
        self.assertAlmostEqual(result.harm, .05)

    def test_one_decision_is_identified_by_the_horizon(self):
        result = safe_single_intervention(1, .73, .13, 0.)
        self.assertAlmostEqual(result.success, 1.)
        self.assertAlmostEqual(result.harm, 0.)

    def test_loose_risk_limit_recovers_the_unrestricted_optimum(self):
        result = safe_single_intervention(45, .9, .02, 1.)
        self.assertAlmostEqual(result.success, coverage((1. / 45,) * 45, 1, .9, .02).observed)

    def test_two_decisions_with_binding_harm_budget(self):
        result = safe_single_intervention(2, .8, .2, .1)
        self.assertAlmostEqual(result.success, .64)
        self.assertAlmostEqual(result.success, result.success_upper)
