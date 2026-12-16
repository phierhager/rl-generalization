import unittest

from wide_transfer.oracle_gain_power import ideal_counts


class OracleGainPowerTest(unittest.TestCase):
    def test_constant_path_sample_requirements_match_the_frozen_alpha(self):
        margin, necessary, betting = ideal_counts(.84, 1., .80, 1 / 18000)
        self.assertAlmostEqual(margin, .032)
        self.assertEqual((necessary, betting), (312, 354))
        _, necessary, betting = ideal_counts(.84, .95, .90, 1 / 18000)
        self.assertEqual((necessary, betting), (1230, 1400))

    def test_no_positive_margin_at_the_target(self):
        with self.assertRaises(ValueError):
            ideal_counts(.6, .8, .8, .05)
