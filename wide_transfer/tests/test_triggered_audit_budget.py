"""Validate the power of first-disagreement quota assignment."""

from itertools import product
from math import prod
from unittest import TestCase

from wide_transfer.triggered_audit_budget import minimum_resets, power


class TriggeredAuditBudgetTests(TestCase):
    def test_reset_assignment_matches_complete_small_multinomial_enumeration(self):
        chance = (.6, .15, .25)
        exact = sum(prod(chance[index] for index in line) for line in product(range(3), repeat=5)
                    if line.count(1) >= 2 and line.count(2) >= 1)
        self.assertAlmostEqual(power(5, .4, 2, 1, .375), exact, 12)

    def test_ordered_quotas_require_fewer_resets_for_the_same_power(self):
        direct = minimum_resets(.2, 97, 40, .8, .5)
        skewed = minimum_resets(.2, 97, 40, .8, 97 / 137)
        triggered = minimum_resets(.2, 97, 40, .8)
        self.assertLess(triggered, skewed)
        self.assertLess(skewed, direct)
        self.assertLess(power(triggered - 1, .2, 97, 40), .8)
        self.assertGreaterEqual(power(triggered, .2, 97, 40), .8)

    def test_absent_disagreement_cannot_fill_nonempty_quotas(self):
        self.assertIsNone(minimum_resets(0., 1, 1, .8))
        self.assertEqual(minimum_resets(1., 1, 1, .8), 2)
        self.assertEqual(minimum_resets(0., 0, 0, .8), 0)
