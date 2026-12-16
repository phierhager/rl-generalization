import unittest

from wide_transfer.protected_screen_bias import binary_null


class ProtectedScreenBiasTest(unittest.TestCase):
    def test_searching_more_equal_candidates_increases_false_nomination(self):
        single = binary_null(3, 1, .5, .02)
        three = binary_null(3, 3, .5, .02)
        self.assertAlmostEqual(single.nomination_probability, .34375)
        self.assertAlmostEqual(three.nomination_probability, .57666015625)
        self.assertAlmostEqual(three.mean_nominated_margin, .491956, places=6)
        self.assertGreater(three.mean_nominated_margin, single.mean_nominated_margin)

    def test_identical_deterministic_returns_never_pass(self):
        result = binary_null(3, 3, 1., 0.)
        self.assertEqual(result.nomination_probability, 0.)
        self.assertIsNone(result.mean_nominated_margin)
