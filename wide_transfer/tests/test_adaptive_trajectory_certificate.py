import unittest
from math import log
from random import Random

from wide_transfer.adaptive_trajectory_certificate import certify


def simulated_log(harm=False, episodes=1200):
    rng = Random(25)
    payouts, losses, compatibilities, weights = [], [], [], []
    assigned = 0
    for _ in range(episodes):
        probability = .7 if assigned else .35
        weights.append((probability, 1. - probability))
        assigned = int(rng.random() >= probability)
        separate = rng.random() < .65
        compatibilities.append((not separate or assigned == 0, not separate or assigned == 1))
        lost = bool(harm and separate and assigned and rng.random() < .2)
        losses.append(lost)
        if not separate:
            payouts.append(.4)
        elif assigned:
            payouts.append(.1 if lost else .94)
        else:
            payouts.append(.35)
    return payouts, losses, compatibilities, weights


class AdaptiveTrajectoryCertificateTests(unittest.TestCase):
    def test_predictable_logging_can_certify_a_supported_difference(self):
        result, = certify(*simulated_log(), reference=0, minimum_gain=.05)
        self.assertIsNotNone(result.first_release)
        self.assertLess(result.first_release, 1200)
        self.assertGreaterEqual(result.max_disagreement_harm_log_e, log(20.))

    def test_harmful_qualified_disagreements_keep_the_certificate_closed(self):
        result, = certify(*simulated_log(harm=True), reference=0, minimum_gain=.05)
        self.assertGreater(result.max_gain_log_e, log(20.))
        self.assertLess(result.max_disagreement_harm_log_e, log(20.))
        self.assertIsNone(result.first_release)

    def test_shared_paths_supply_no_evidence_for_changing_the_policy(self):
        result, = certify([.8] * 200, [False] * 200, [(True, True)] * 200, [(.5, .5)] * 200, reference=0)
        self.assertIsNone(result.first_release)
        self.assertAlmostEqual(result.max_gain_log_e, 0.)
        self.assertAlmostEqual(result.max_disagreement_harm_log_e, 0.)

    def test_unlogged_bank_cannot_supply_a_certificate(self):
        with self.assertRaisesRegex(ValueError, 'positive normalized'):
            certify([.9], [False], [(True, False)], [(1., 0.)], reference=0)
