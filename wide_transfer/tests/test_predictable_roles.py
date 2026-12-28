import unittest
from itertools import product
from math import prod

from wide_transfer.predictable_roles import bound, event_probability
from wide_transfer.role_averaged_harm import upper_harm


class PredictableRolesTest(unittest.TestCase):
    def test_assignment_integration_matches_exact_enumeration(self):
        probabilities = (.95, .02, .005)
        exact = sum(prod(p if operational else 1. - p for p, operational in zip(probabilities, bits, strict=True))
                    for bits in product((False, True), repeat=3) if any(bits))
        self.assertAlmostEqual(event_probability(probabilities), exact)
        self.assertEqual(event_probability(()), 0.)
        self.assertEqual(event_probability((0., 1.)), 1.)

    def test_constant_schedule_agrees_with_the_registered_estimator(self):
        counts = [0, 1, 2, 0, 1] * 60
        old = upper_harm(counts, .025, 2, .005)
        replay = bound(((.025,) * count for count in counts), .025, 2, .005)
        self.assertAlmostEqual(old.mean, replay.mean)
        self.assertAlmostEqual(old.upper, replay.upper)

    def test_only_preassigned_roles_of_harmful_trials_count(self):
        low = bound([(.01,)] * 256, .95, 2, .001)
        high = bound([(.95,)] * 256, .95, 2, .001)
        self.assertLess(low.upper, .05)
        self.assertGreater(high.upper, .95)

    def test_fails_closed_on_invalid_or_extra_assignments(self):
        for traces in ([()], [(.3,)], [(.1, .1)], [(float('nan'),)]):
            if traces == [()]:
                self.assertEqual(bound(traces, 0., 1, .05).upper, 0.)
            else:
                with self.assertRaises(ValueError):
                    bound(traces, .2, 1, .05)
