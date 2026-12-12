import json
import unittest

from online_study.learning import Controller, Representation
from wide_transfer.envelope_panel import Family
from wide_transfer.repair_validation_transfer import ARMS as VALIDATION_ARMS, run as run_validation
from wide_transfer.scope_monitor_evaluation import Evaluation, LAWS
from wide_transfer.scope_monitor_study import validate
from wide_transfer.scope_monitor_transfer import ARMS, run
from wide_transfer.scope_shift_monitor import ScopeShift, audit_scope
from wide_transfer.tests.test_repair_validation import ChallengeFixture


class ScopeShiftTests(unittest.TestCase):
    def test_audited_coverage_holes_do_not_signal_every_burst(self):
        monitor = ScopeShift(audit_scope(192, 24))
        stationary = [True] * 3 + [False] * 21
        self.assertFalse(any(monitor.add(event) for event in stationary * 20))
        self.assertTrue(any(monitor.add(True) for _ in range(16)))

    def test_no_calibration_produces_no_rate_alarm(self):
        monitor = ScopeShift(audit_scope(0, 0))
        self.assertFalse(any(monitor.add(True) for _ in range(64)))

    def test_control_reproduces_the_complete_sealed_lease(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        for decoy in (False, True):
            native = ChallengeFixture(30000, decoy)
            previous = run_validation(native, reference, 'scope-match', .25, VALIDATION_ARMS[1], lambda _: native.raw)
            native = ChallengeFixture(30000, decoy)
            current = run(native, reference, 'scope-match', .25, ARMS[0], lambda _: native.raw)
            audit = current.pop('initial_scope')
            self.assertGreater(audit['trials'], 100)
            self.assertEqual(audit['withdrawals'], 0)
            current['repair'].pop('scope_audit')
            current.pop('withdrawal_trials')
            for alarm in current['alarms']:
                alarm.pop('trial')
            self.assertEqual(current, previous)

    def test_moved_reading_leaves_guarded_repair_available(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        for decoy in (False, True):
            native = ChallengeFixture(30000, decoy)
            current = run(native, reference, 'scope-new', .25, ARMS[1], lambda _: native.raw)
            self.assertEqual(current['alarms'][0]['cause'], 'scope')
            self.assertLess(current['alarms'][0]['time'] - 30000, 384)
            self.assertEqual(current['repair']['approved'], not decoy)
            self.assertEqual(current['raw_losses'], [])
            self.assertFalse(native.challenge)

    def test_original_shard_verifier_replays_the_scope_rule(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        witness = Controller(Representation(), 0, {(0,): (1,) * 11 + (3,) * 3})
        panel = Evaluation('scope-monitoring-fixture', {'fixture': Family(14)}, lambda _: LAWS,
                           lambda _family, law, time, _seed: ChallengeFixture(time, law == 'aliased'),
                           lambda _: reference, lambda _world, _law: witness, lambda _family, _law: .25,
                           lambda world, _: world.raw, lambda _family, _law: 1.)
        identity = 'fixture', 'dynamics', 7
        row = json.loads(json.dumps(panel.case(*identity)))
        validate(panel, row, identity)
        self.assertEqual({cell['arm'] for cell in panel.aggregate(*identity[:2], [row])}, set(ARMS))
        row['arms'][ARMS[1]]['alarms'][0]['cause'] = 'return'
        with self.assertRaisesRegex(ValueError, 'registered scope stream'):
            validate(panel, row, identity)
