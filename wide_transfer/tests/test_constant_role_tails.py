import unittest

from wide_transfer.constant_role_tails import upper_harm
from wide_transfer.predictable_roles import event_probability
from wide_transfer.study import upper_binomial


class ConstantRoleTailsTest(unittest.TestCase):
    def test_one_lease_scales_the_exact_binomial_bound(self):
        counts = [0] * 85 + [1] * 15
        test = upper_harm(counts, .95, 1, .01)
        self.assertAlmostEqual(test.mean, .95 * .15)
        self.assertAlmostEqual(test.upper, .95 * upper_binomial(15, 100, .01))

    def test_sparse_losses_match_the_integration_and_tighten_rare_event_fixture(self):
        counts = [0] * 999 + [1] * 25
        test = upper_harm(counts, .95, 2, .01 / 294.)
        self.assertAlmostEqual(test.mean, .023193359375)
        self.assertAlmostEqual(test.upper, .04778786877821765)

    def test_multiple_leases_and_extreme_roles(self):
        counts = [0, 1, 1, 3]
        test = upper_harm(counts, .7, 3, .05)
        self.assertAlmostEqual(test.mean, sum(event_probability([.7] * count) for count in counts) / len(counts))
        self.assertEqual(upper_harm(counts, 0., 3, .05).upper, 0.)
        self.assertAlmostEqual(upper_harm(counts, 1., 3, .05).upper, upper_binomial(3, 4, .05))
