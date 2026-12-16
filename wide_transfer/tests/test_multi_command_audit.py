import unittest

import numpy as np

from wide_transfer.multi_command_audit import choose


class MultiCommandAuditTests(unittest.TestCase):
    def test_one_log_certifies_the_safe_contextual_policy(self):
        random = np.random.default_rng(1443)
        samples = 6000
        context = random.choice([1, 2], samples)
        reached = random.random(samples) < .83
        assigned = random.integers(0, 4, samples)
        payout = np.where(~reached | (assigned == 0), .5, (assigned == context).astype(float))
        policies = {"feedback": context, "fixed": np.ones(samples, dtype=int), "unsafe": np.full(samples, 3, dtype=int)}
        result = choose(payout, assigned, reached, np.zeros(samples, dtype=int), policies,
                        commands=3, harm_below=.5, min_gain=.2, risk=.05)
        self.assertTrue(result.certified)
        np.testing.assert_allclose(result.probabilities, [0., 1., 0., 0.])
        feedback, fixed, unsafe = result.proposal_bounds
        self.assertGreater(feedback.exposure_lower, .80)
        self.assertGreater(feedback.gain_lower, .38)
        self.assertLess(feedback.conditional_harm_upper, .01)
        self.assertLess(fixed.gain_lower, 0.)
        self.assertEqual(unsafe.conditional_harm_upper, 1.)

    def test_abstains_without_candidate_matches_and_rejects_unsafe_reference_data(self):
        arguments = dict(assigned=[0, 1, 0, 1], reached=[True] * 4, reference=[0] * 4,
                         policies={"unsupported": [2] * 4}, commands=2, harm_below=.5, min_gain=.02, risk=.05)
        result = choose([.5, 1., .5, 1.], **arguments)
        self.assertFalse(result.certified)
        self.assertEqual(result.probabilities, (1., 0.))
        with self.assertRaises(ValueError):
            choose([0., 1., .5, 1.], **arguments)
