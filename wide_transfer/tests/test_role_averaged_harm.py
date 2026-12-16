import unittest

from wide_transfer.role_averaged_harm import upper_harm


class RoleAveragedHarmTests(unittest.TestCase):
    def test_trace_conditional_probability_for_two_leases(self):
        result = upper_harm([0, 1, 2], .025, 2, .005)
        expected = (.025 + (1. - .975 ** 2)) / 3
        self.assertAlmostEqual(result.mean, expected)
        self.assertGreaterEqual(result.upper, result.mean)
        self.assertLessEqual(result.upper, .05)

    def test_averaging_retains_raw_probe_events(self):
        counts = [1] * 220 + [0] * 36
        bound = upper_harm(counts, .025, 2, .02 / 300)
        self.assertLess(bound.upper, .026)
        with self.assertRaises(ValueError):
            upper_harm([3], .025, 2, .005)
