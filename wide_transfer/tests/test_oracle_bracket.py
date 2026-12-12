import unittest

from wide_transfer.oracle_bracket import compare


class OracleBracketTests(unittest.TestCase):
    def test_tight_bracket_can_certify_when_ceiling_is_inconclusive(self):
        returns = [.80] * 1024
        feasible = [.86] * 1024
        tight = compare(returns, feasible, [.86] * 1024, .25, .8, .001)
        ceiling = compare(returns, feasible, [1] * 1024, .25, .8, .001)
        self.assertTrue(tight.certified)
        self.assertFalse(tight.shortfall)
        self.assertFalse(ceiling.certified)
        self.assertFalse(ceiling.shortfall)

    def test_feasible_controller_can_establish_shortfall(self):
        result = compare([.40] * 256, [.80] * 256, [1] * 256, .25, .8, .001)
        self.assertTrue(result.shortfall)
        self.assertFalse(result.certified)

    def test_zero_feasible_gain_is_insufficient_evidence(self):
        result = compare([.25] * 256, [.25] * 256, [.25] * 256, .25, .8, .001)
        self.assertEqual(result.feasible_gain_lower, 0)
        self.assertFalse(result.certified)
        self.assertFalse(result.shortfall)
