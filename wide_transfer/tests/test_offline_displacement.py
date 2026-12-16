import unittest

import numpy as np

from wide_transfer.offline_displacement import DisagreementAudit, select, select_triggered


def choose(samples):
    counts = [samples // 5, 2 * samples // 5, 2 * samples // 5]
    logged_commands = np.repeat([[0, 0, 4], [0, 1, -1], [0, 2, -1]], counts, axis=0)
    reference = np.repeat([[0, 0, 3], [0, 2, -1], [0, 2, -1]], counts, axis=0)
    proposals = {name: np.repeat([[0, 0, 6], [0, action, -1], [0, action, -1]], counts, axis=0)
                 for name, action in (("supported", 1), ("unobserved", 5))}
    logger = np.repeat([[1., 1., 1.], [1., .5, 1.], [1., .5, 1.]], counts, axis=0)
    lengths = np.repeat([3, 2, 2], counts)
    payouts = np.repeat([.7, 1., .5], counts)
    return select(payouts, logged_commands, logger, lengths, reference, proposals, reference_harm_upper=0.,
                  harm_below=.5, gain_target=.2, risk_limit=.05, alpha=.05, cap=2., shared_continuation_at=2)


class OfflineDisplacementTests(unittest.TestCase):
    def test_selects_a_supported_improvement_with_a_shared_unlogged_continuation(self):
        result = choose(20000)
        self.assertTrue(result.certified)
        self.assertEqual(result.probabilities, (0., 1., 0.))
        _, supported, unobserved = result.bounds
        self.assertGreater(supported.gain_lower, .36)
        self.assertGreater(supported.disagreement_lower, .77)
        self.assertLess(supported.episode_harm_upper / supported.disagreement_lower, .05)
        self.assertEqual(supported.disagreement_lower, unobserved.disagreement_lower)
        self.assertLess(unobserved.gain_lower, 0.)

    def test_abstains_when_even_the_supported_candidate_cannot_clear_both_risk_caps(self):
        result = choose(10000)
        self.assertFalse(result.certified)
        self.assertEqual(result.probabilities, (1., 0., 0.))

    def test_randomizing_after_disagreement_can_certify_with_fewer_complete_trials(self):
        reference = (.5,) * 160
        audits = {
            "protected": DisagreementAudit(400, (1.,) * 160, reference),
            "harmful": DisagreementAudit(400, (0.,) * 16 + (1.,) * 144, reference),
        }
        result = select_triggered(audits, reference_harm_upper=0., harm_below=.5, gain_target=.2, risk_limit=.05, alpha=.05)
        self.assertTrue(result.certified)
        self.assertEqual(result.probabilities, (0., 1., 0.))
        _, protected, harmful = result.bounds
        self.assertGreater(protected.gain_lower, .2)
        self.assertLess(protected.episode_harm_upper / protected.disagreement_lower, .05)
        self.assertGreater(harmful.episode_harm_upper, .05)
