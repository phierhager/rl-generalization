import unittest

from wide_transfer.challenge_assay import independent_pair_power, measure


class ChallengeAssayTest(unittest.TestCase):
    def test_positive_control_can_confirm_amplification_within_pairs(self):
        report = measure([False] * 48, [True] * 22 + [False] * 26, .05)
        self.assertEqual(report.challenge_only, 22)
        self.assertAlmostEqual(report.positive_effect_p, .5 ** 22)
        self.assertGreater(report.lower_difference, .20)

    def test_a_placebo_mode_supplies_no_evidence_of_amplification(self):
        logs = [True, False] * 24
        result = measure(logs, logs, .05)
        self.assertLess(result.lower_difference, 0.)
        self.assertEqual(result.positive_effect_p, 1.)

    def test_an_exact_test_distinguishes_detection_power_from_the_error_budget(self):
        self.assertLess(independent_pair_power(.006, .45, 12, .02), .5)
        self.assertGreater(independent_pair_power(.006, .45, 24, .02), .97)
        self.assertLessEqual(independent_pair_power(.20, .20, 48, .02), .02)
