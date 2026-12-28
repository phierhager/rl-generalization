import unittest

import numpy as np

from wide_transfer.conditional_continuation_certificate import certify, maximize_departure


class ConditionalContinuationCertificateTest(unittest.TestCase):
    def test_missing_program_can_be_replaced_by_retreat(self):
        contexts = np.tile([0, 0, 1, 1], 1500)
        assigned = np.tile([0, 1, 0, 0], 1500)
        payouts = np.tile([.5, .9, .5, .5], 1500)
        tested, = certify(contexts, assigned, payouts, [[.5, .5], [1., 0.]], [[1, 1]], 0, .5)
        self.assertEqual(tested.missing_mass, .5)
        self.assertFalse(tested.complete.certified)
        self.assertGreaterEqual(tested.complete.harm_upper, .5)
        self.assertTrue(tested.scoped.conditional_certified)
        self.assertGreater(tested.scoped.gain_lower, .15)
        self.assertEqual(maximize_departure((tested,), conditional=True).programs, (1, 0))

    def test_positive_gain_cannot_certify_a_harmful_supported_program(self):
        payouts = np.tile([.5, .9, .5, .9, .5, .9, .5, .25], 1500)
        assigned = np.tile([0, 1], len(payouts)//2)
        tested, = certify(np.zeros_like(assigned), assigned, payouts, [[.5, .5]], [[1]], 0, .5)
        self.assertGreater(tested.complete.gain_lower, 0.)
        self.assertGreater(tested.complete.harm_upper, .05)
        self.assertIsNone(maximize_departure((tested,)))

    def test_contradicted_reference_stops_certification(self):
        with self.assertRaisesRegex(ValueError, 'reference payouts contradict'):
            certify([0, 0], [0, 1], [.49, .9], [[.5, .5]], [[1]], 0, .5)


if __name__ == '__main__':
    unittest.main()
