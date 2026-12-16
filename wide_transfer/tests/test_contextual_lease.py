from math import expm1, fsum, log1p
import unittest

from wide_transfer.contextual_lease import mean_available, select
from wide_transfer.offline_displacement import PolicyBounds


class ContextualLeaseTests(unittest.TestCase):
    def test_available_fraction_matches_the_service_schedule(self):
        for risk in (0., .00013, .2, 1.):
            expected = fsum((1. - risk) ** request for request in range(380)) / 380
            self.assertAlmostEqual(mean_available(risk, 380), expected)

    def test_lease_retains_oracle_gain_in_the_safe_context(self):
        safe = PolicyBounds(.66, 0., .84, .88)
        risky = PolicyBounds(.05, .003, .055, .08)
        unknown = PolicyBounds(-.01, .03, .005, .02)
        settings = dict(assignment=.95, gain_target=.80 * .71, harm_limit=.05)
        plan = select(dict(safe=safe, risky=risky, unknown=unknown), 380, **settings)
        self.assertTrue(plan.certified)
        self.assertEqual(plan.attempt_probabilities['safe'], 1.)
        expected = -expm1(log1p(-.05 / .95) / 380) / .003
        self.assertAlmostEqual(plan.attempt_probabilities['risky'], expected)
        self.assertEqual(plan.attempt_probabilities['unknown'], 0.)
        self.assertLessEqual(plan.operational_harm_upper, .05)
        self.assertGreater(plan.gain_lower, .86 * .71)
        self.assertGreater(plan.displacement_lower, .77)

        pooled = PolicyBounds(.71, .003, .895, .96)
        self.assertFalse(select(dict(pooled=pooled), 380, **settings).certified)

    def test_no_harm_budget_allows_independently_safe_context(self):
        bounds = dict(safe=PolicyBounds(.6, 0., .9, .9), risky=PolicyBounds(.05, .02, .1, .1))
        plan = select(bounds, 10, assignment=1., gain_target=.50, harm_limit=0.)
        self.assertTrue(plan.certified)
        self.assertEqual(plan.attempt_probabilities, dict(safe=1., risky=0.))
        self.assertEqual(plan.operational_harm_upper, 0.)
