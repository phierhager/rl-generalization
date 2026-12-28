from types import SimpleNamespace
import unittest

from online_study.learning import Controller, Representation
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.triggered_audit_transfer import CLOCK, certify, generate_bank, offer


class TriggeredAuditTransferTests(unittest.TestCase):
    def test_timed_replacement_continues_under_reference_on_actual_history(self):
        reference = Controller(Representation(last_action=True), 0, {(5, 2): (3,) * 8})
        policy = offer(reference, (0, 1, 2))
        state = policy.representation.start(5)
        self.assertEqual(policy.action(state, 8), 2)
        state = policy.representation.advance(state, 2, 5)
        self.assertEqual(policy.action(state, 7), 3)
        self.assertEqual(policy.action(state, 1), 0)

    def test_bank_contains_only_complete_protected_command_changes(self):
        interface = SimpleNamespace(horizon=23, fallback=0, protected=(0, 1, 2), deployment=(0, 1, 2, 3))
        bank = generate_bank(interface, "frozen bank")
        self.assertEqual(bank, generate_bank(interface, "frozen bank"))
        self.assertEqual(len(bank), 8)
        self.assertTrue(all(start + width < interface.horizon and command in (1, 2) for start, width, command in bank))

    def test_conditional_audit_scores_the_raw_outcome_under_the_payout_floor(self):
        records = []
        for index in range(CLOCK[1]):
            candidate = bool(index % 2)
            changed = index % 10 < 8
            value = (1. if candidate else .45) if changed else .5
            records.append(AuditEpisode(candidate, changed, value, value, index + 1))
        outcome = certify(records, .25, 250)
        self.assertTrue(outcome["final"]["first_disagreement"]["approved"])
        self.assertEqual(outcome["sampled"]["time"], 250)

        adverse = [AuditEpisode(record.candidate, record.disagreement, 0., .25, record.finished)
                   if record.candidate and record.disagreement and index % 4 == 1 else record
                   for index, record in enumerate(records)]
        rejected = certify(adverse, .25, 250)
        self.assertFalse(rejected["final"]["first_disagreement"]["approved"])
        self.assertGreater(rejected["final"]["first_disagreement"]["conditional_harm_upper"], .05)
