import math
import unittest

from wide_transfer.context_probe_budget import evaluate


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
