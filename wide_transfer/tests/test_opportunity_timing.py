import unittest

from wide_transfer.opportunity_timing import coverage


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
