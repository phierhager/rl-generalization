import unittest

from block_frontier import TARGETS, Blocks


class BlockFrontierTests(unittest.TestCase):
    def test_interactions_create_a_sign_reversal(self):
        blocks = Blocks(2, 4)
        model = TARGETS["within_bound"]
        self.assertGreater(blocks.evaluate(0.25, model, False).return_, blocks.baseline)
        self.assertLess(blocks.evaluate(0.40, model, False).return_, blocks.baseline)

    def test_one_deviation_removes_repeat_risk_at_matched_exposure(self):
        blocks = Blocks(3, 1)
        model = TARGETS["within_bound"]
        independent = blocks.evaluate(0.25, model, False)
        limited = blocks.evaluate(0.25, model, True)
        self.assertAlmostEqual(independent.alternative_mass, limited.alternative_mass)
        self.assertGreater(limited.return_, independent.return_)
        self.assertEqual(blocks.evaluate(0.25, (model[0], 0), True), limited)

    def test_guarded_rate_is_feasible(self):
        with self.assertRaises(ValueError):
            Blocks(4, 4).evaluate(0.30, TARGETS["invariant"], True)


if __name__ == "__main__":
    unittest.main()
