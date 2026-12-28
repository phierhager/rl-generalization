import unittest

from wide_transfer.early_challenge_confirmation import Confirmation, operating_characteristics


class EarlyChallengeConfirmationTests(unittest.TestCase):
    def test_strong_effect_stops_early(self):
        assay = Confirmation()
        for _ in range(8):
            self.assertIsNone(assay.add(False, True))
        self.assertTrue(assay.add(False, True))
        with self.assertRaises(ValueError):
            assay.add(False, True)

    def test_futility_stops_a_concordant_stream(self):
        assay = Confirmation()
        while assay.supported is None:
            assay.add(False, False)
        self.assertFalse(assay.supported)
        self.assertLess(assay.pairs, 32)

    def test_exact_power_and_cost_at_informative_and_decoy_risks(self):
        approval, cost = operating_characteristics(.006, .45)
        self.assertGreater(approval, .995)
        self.assertLess(cost, 21.)
        for risk in (.006, .10, .25, .50, .90):
            with self.subTest(risk=risk):
                false_approval, _ = operating_characteristics(risk, risk)
                self.assertLessEqual(false_approval, .02)
