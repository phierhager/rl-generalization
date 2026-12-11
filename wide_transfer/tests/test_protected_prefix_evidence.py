from unittest import TestCase

from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.protected_prefix_evidence import PrefixGate, audit_prefix, certificate, event_upper


FLOOR, TAIL = .25, .0125


def trial(index, different, candidate, raw):
    return AuditEpisode(candidate, different, raw, max(FLOOR, raw), index + 1)


class ProtectedPrefixEvidenceTests(TestCase):
    def test_first_joint_crossing_is_prefix_stable(self):
        episodes = [trial(i, True, bool(i % 2), .75 if i % 2 else FLOOR) for i in range(384)]
        crossing = audit_prefix(episodes, FLOOR, TAIL).joint
        self.assertIsNotNone(crossing)
        self.assertIsNone(audit_prefix(episodes[:crossing - 1], FLOOR, TAIL).joint)
        self.assertEqual(audit_prefix(episodes[:crossing], FLOOR, TAIL).joint, crossing)
        gate = PrefixGate(FLOOR, TAIL)
        streamed = next(row.finished for row in episodes if gate.add(row))
        self.assertEqual(streamed, crossing)
        proof = certificate(episodes[:crossing], FLOOR, TAIL)
        self.assertTrue(proof['approved'])
        self.assertGreaterEqual(proof['lower_gain'], .02)
        self.assertLessEqual(proof['harm_upper'], .05)
        self.assertLessEqual(proof['conditional_harm_upper'], .05)

    def test_conditional_risk_can_block_an_unconditionally_safe_gain(self):
        episodes = []
        for i in range(4800):
            candidate = bool(i % 2)
            different = i % 100 < 20
            raw = 0. if i % 100 == 1 else .90 if candidate and different else FLOOR
            episodes.append(trial(i, different, candidate, raw))
        evidence = audit_prefix(episodes, FLOOR, TAIL)
        self.assertIsNotNone(evidence.gain)
        self.assertIsNotNone(evidence.harm)
        self.assertIsNone(evidence.exposed_harm)
        self.assertIsNone(evidence.joint)

    def test_unconditional_risk_requires_its_own_evidence(self):
        episodes = []
        for i in range(4800):
            candidate = bool(i % 2)
            different = i % 100 >= 20
            raw = 0. if i % 100 < 8 else .75 if candidate and different else FLOOR
            episodes.append(trial(i, different, candidate, raw))
        evidence = audit_prefix(episodes, FLOOR, TAIL)
        self.assertIsNotNone(evidence.gain)
        self.assertIsNone(evidence.harm)
        self.assertIsNotNone(evidence.exposed_harm)
        self.assertIsNone(evidence.joint)

    def test_time_uniform_calibration_uses_events_and_reserve(self):
        self.assertEqual(event_upper(0, 0, TAIL), 1.)
        self.assertGreater(event_upper(2, 100, TAIL), event_upper(0, 100, TAIL))
        self.assertGreater(event_upper(0, 100, TAIL), event_upper(0, 200, TAIL))
