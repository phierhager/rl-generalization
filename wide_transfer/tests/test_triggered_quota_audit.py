"""Check complete randomized quota audits and their risk accounting."""

from unittest import TestCase

from online_study.learning import Controller, Representation
from wide_transfer.disagreement_switch_bounds import certify_quota
from wide_transfer.tests.test_fixed_disagreement_audit import ProtectedWorld
from wide_transfer.triggered_quota_audit import record


class TriggeredQuotaAuditTests(TestCase):
    def test_preserves_shared_outcomes_and_meets_both_quotas(self):
        representation = Representation()
        reference = Controller(representation, 0)
        candidate = Controller(representation, 0, {(1,): (1, 1, 1)})
        world = ProtectedWorld()
        counts = (40, 97)
        result = record(world, reference, candidate, 384, counts, 1536, 'quotas', .5)
        self.assertTrue(result.complete)
        self.assertEqual(result.candidate, (1.,) * 97)
        self.assertEqual(result.incumbent, (.5,) * 40)
        self.assertEqual(result.shared, (.5,) * (384 - result.disagreements))
        self.assertEqual(result.interactions, 768)
        bound = certify_quota(result, raw_floor=.5, gain_target=.10)
        self.assertTrue(bound.approved)
        self.assertLess(bound.changed_harm_upper, .05)

    def test_incomplete_quotas_abstain(self):
        reference = Controller(Representation(), 0)
        world = ProtectedWorld()
        result = record(world, reference, reference, 160, (30, 97), 640, 'quotas', .5)
        self.assertFalse(result.complete)
        self.assertEqual(result.disagreements, 0)
        self.assertFalse(certify_quota(result, raw_floor=.5, gain_target=.05).approved)

    def test_does_not_use_a_partial_budget(self):
        reference = Controller(Representation(), 0)
        world = ProtectedWorld()
        self.assertIsNone(record(world, reference, reference, 160, (30, 97), 639, 'quotas', .5))
        self.assertIsNone(record(world, reference, reference, 160, (30, 97), 640, 'quotas', None))
        self.assertEqual(world.spent, 0)
