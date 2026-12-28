import math
import unittest

from wide_transfer.context_probe_budget import balanced_requirements, evaluate


class ContextProbeBudgetTests(unittest.TestCase):
    def test_fixed_length_probes_match_the_binomial_experiment(self):
        frequency = .23
        design = evaluate(45, 22, frequency, 12 * 46, 4, stop_unmatched=False)
        expected = sum(math.comb(12, n) * frequency ** n * (1 - frequency) ** (12 - n) for n in range(4, 13))
        self.assertAlmostEqual(design.expected_matches, 12 * frequency)
        self.assertAlmostEqual(design.enough_matches, expected)

    def test_early_retreat_saves_more_at_an_earlier_decision(self):
        first, middle, later = (evaluate(45, age, .23, 12 * 46, 4) for age in (0, 11, 22))
        self.assertGreater(first.enough_matches, .9999)
        self.assertAlmostEqual(middle.enough_matches, .95639, places=5)
        self.assertAlmostEqual(later.enough_matches, .66706, places=5)
        self.assertGreater(first.expected_matches, middle.expected_matches)
        self.assertGreater(middle.expected_matches, later.expected_matches)

    def test_impossible_and_certain_events(self):
        self.assertEqual(evaluate(14, 3, 1., 44, 3).enough_matches, 0.)
        self.assertEqual(evaluate(14, 3, 1., 45, 3).enough_matches, 1.)
        self.assertEqual(evaluate(14, 3, 0., 100, 1).expected_matches, 0.)

    def test_balancing_more_branches_reduces_pair_coverage_for_a_rare_event(self):
        self.assertEqual(balanced_requirements(2, 3), (6, 6))
        self.assertEqual(balanced_requirements(4, 3), (10, 12))
        first = [evaluate(45, 22, .23, 18 * 46, balanced_requirements(branches, 3)[0]).enough_matches for branches in (2, 4)]
        self.assertAlmostEqual(first[0], .68601, places=5)
        self.assertAlmostEqual(first[1], .04311, places=5)
        self.assertAlmostEqual(evaluate(45, 22, .7, 18 * 46, 10).enough_matches, .99955, places=5)
